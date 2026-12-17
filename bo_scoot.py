import torch
import argparse
import os
import logging
import tqdm
import subprocess
import json
import time
import math

from utils import gen_res_dir_path, read_historical_data
import pandas as pd
import numpy as np
from hebo.design_space.design_space import DesignSpace
from hebo.optimizers.general import GeneralBO
from hebo.optimizers.hebo_constr import HEBOConstr
from transformers import AutoConfig
from runtime_config import load_config, config_id, tp_choices, search_parameters, TUNED
from benchmark_pipeline import run_candidate
from process_lifecycle import Cancellation, CandidateError, TrialCancelled
from sklearn.ensemble import RandomForestRegressor

pd.set_option('display.max_rows', None)

pd.set_option('display.max_columns', None)

pd.set_option('expand_frame_repr', False)

RES_DIR_PREFIX = 'scoot'
RES_DIR = './tune_res'
LOG_DIR = os.path.join(RES_DIR,'logs')
RAW_DIR = os.path.join(RES_DIR,'raw')
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default="tuner_conf/runtime.json")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--request_rate", type=int, default=20)
    parser.add_argument("--num_requests", type=int, default=1000)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Name of the model.",
    )
    parser.add_argument(
        "--total_resource",
        type=str,
        required=True,
        help="Total Resources",
    )
    parser.add_argument("--bo_loop", type=int, default=50)
    parser.add_argument("--bo_batch_size", type=int, default=1)
    parser.add_argument(
        "--exp_num",
        type=int,
        default=1,
        help="Total experiment run time",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="sharegpt"
    )

    parser.add_argument(
        "--num_obj",
        type=int, choices=[1, 2, 3],
        default=3)

    parser.add_argument(
        "--pressure_test",
        action='store_true')
    return parser


def obj(rec, gpu_nums, res_dir_path, args, min_world_size=1):
    candidate = {name: rec.iloc[0][name].item() if hasattr(rec.iloc[0][name], 'item')
                 else rec.iloc[0][name] for name in TUNED}
    try:
        result = run_candidate(candidate, gpu_nums, args, res_dir_path)
        metrics = [-result['request_throughput'], result['mean_ttft_ms'], result['mean_tpot_ms']]
        if not all(math.isfinite(value) for value in metrics):
            raise ValueError('Non-finite benchmark metrics')
        return np.array([metrics[:args.num_obj]])
    except CandidateError:
        logging.exception('Candidate failed: %s', candidate)
        return None


def read_rec_history(rec_history_file_path):
    if os.path.exists(rec_history_file_path):
        with open(rec_history_file_path, 'r') as fp:
            rec_history_data = json.load(fp)
            failed_num = len([item for item in rec_history_data if item['obj'] is None])
            return failed_num, rec_history_data
    else:
        return 0, []


def obtain_random_forest_train_set(rec_history):
    x = []
    y = []
    for data_item in rec_history:
        x.append([
            data_item['rec'][0]['tp'],
            data_item['rec'][0]['max_num_seqs'],
            data_item['rec'][0]['max_num_batched_tokens'],
            data_item['rec'][0]['block_size'],
            1 if data_item['rec'][0]['enable_chunked_prefill'] else 0,
            1 if data_item['rec'][0]['enable_prefix_caching'] else 0,
            1 if data_item['rec'][0]['disable_custom_all_reduce'] else 0,
        ])
        y.append(0 if data_item['obj'] is None else 1)
    return {'train_x': x, 'train_y': y}


def random_forest_regressor(train_set):
    x = train_set['train_x']
    y = train_set['train_y']
    if x and y and len(x) >= (len(x[0]) - 1):
        rfr = RandomForestRegressor()
        rfr.fit(x, y)
        return rfr
    else:
        return None


def compute_delta_and_continuous_right(rec_history):
    delta = 0.5
    continuous_right = 0
    if rec_history:
        init_train_size = len(rec_history[0]['rec'][0])
        if len(rec_history) >= init_train_size:  
            for i in range(init_train_size, len(rec_history)):
                if rec_history[i]['obj'] is None:
                    delta = round(min(0.75, max(delta + 0.05, 0.5)), 3)
                    continuous_right = 0
                else:
                    continuous_right += 1
                    if continuous_right > 5:
                        continuous_right = continuous_right - 5
                        delta = round(max(0.25, delta - 0.05), 3)
    return delta, continuous_right


def main(args):
    print(f'Input Tuning Arguments: {args}')
    gpu_nums = torch.cuda.device_count()
    args.config = os.path.abspath(args.config)
    args.fixed_config = load_config(args.config)
    version = subprocess.check_output([args.fixed_config['runtime']['server_python'], '-c',
        "from importlib.metadata import version; print(version('vllm'))"], text=True).strip()
    if version != '0.28.0':
        raise ValueError(f'Expected vLLM 0.28.0 in server_python, found {version}')
    choices = tp_choices(gpu_nums, args.fixed_config)
    if not choices:
        raise ValueError('No valid TP × PP allocation for available GPUs')
    if args.bo_batch_size != 1:
        raise ValueError('Only bo_batch_size=1 is supported')
    if args.bo_loop < 1 or args.num_requests < 1 or args.request_rate <= 0:
        raise ValueError('bo_loop, num_requests and request_rate must be positive')
    max_sequence_length = args.fixed_config['server'].get('max_model_len')
    if max_sequence_length is None:
        model_config = AutoConfig.from_pretrained(args.model_path,
            trust_remote_code=args.fixed_config['server']['trust_remote_code'])
        text_config = getattr(model_config, 'text_config', model_config)
        max_sequence_length = getattr(text_config, 'max_position_embeddings',
            getattr(text_config, 'max_sequence_length', getattr(text_config, 'seq_length', 4096)))
    if type(max_sequence_length) is not int or max_sequence_length < 1:
        raise ValueError('Set server.max_model_len to a positive integer')
    # Use exactly the same length limit for the server and search constraints.
    args.fixed_config['server']['max_model_len'] = max_sequence_length

    identity = dict(args.fixed_config, model_path=os.path.abspath(args.model_path),
                    dataset_path=os.path.abspath(args.dataset_path), num_obj=args.num_obj,
                    pressure_test=args.pressure_test, gpu_count=gpu_nums, vllm_version='0.28.0')
    run_id = config_id(identity)
    logging.basicConfig(
        filename=os.path.join(LOG_DIR, f'bo_{args.bo_batch_size}_{args.model}_{args.total_resource}_num_requests{args.num_requests}_request_rate{args.request_rate}_{args.dataset_name}.log'),
        level=logging.INFO)

    for e in range(args.exp_num):
        res_dir_path = gen_res_dir_path(args.model, args.request_rate, args.num_requests, args.total_resource,
                                        args.dataset_name, RES_DIR, exp=e, bo=True, dir_prefix=RES_DIR_PREFIX + '_v028_' + run_id)
        with open(os.path.join(res_dir_path, 'settings.json'), 'w') as fp:
            json.dump(identity, fp, indent=2)
        args.config = os.path.abspath(os.path.join(res_dir_path, 'runtime.json'))
        with open(args.config, 'w') as fp:
            json.dump(args.fixed_config, fp, indent=2)
        print(res_dir_path)
        os.environ["RES_DIR_PATH"] = res_dir_path

        logging.info(f"New BO loop of experiment {e} begins!!!")

        # 1. observe historical data
        xx, yy = read_historical_data(res_dir_path, args.num_obj)

        # 2. DesignSpace
        min_world_size = min(choices)

        logging.info(f"Min World Size: {min_world_size}, "
                     f"Max World Size: {gpu_nums}"
                    )
        para_dict = search_parameters(min_world_size, max(choices), max_sequence_length)

        space = DesignSpace().parse(para_dict)

        # 3. BO optimizer
        # 3.1 sample ref point
        if len(xx) > 0 and len(yy) > 0:
            # The first run in the history is ref point
            ref_point = np.array(yy[0])
            logging.info(f'input for ref point is {xx[0]} ')
        else: 
            ref_rec = pd.DataFrame.from_dict(
                {
                "tp": [min_world_size],
                "max_num_seqs": [256],
                "max_num_batched_tokens": [max(4096, max_sequence_length)],
                "block_size": [16],
                "enable_chunked_prefill": [False],
                "enable_prefix_caching": [False],
                "disable_custom_all_reduce": [False],
                 })
            ref_point = obj(ref_rec, gpu_nums, res_dir_path, args, min_world_size=min_world_size)
            if ref_point is None:
                raise RuntimeError('Reference candidate failed; inspect trial logs before tuning')
            logging.info(f'ref config: {ref_rec}')
            logging.info(f'ref obj: {ref_point}')
            xx, yy = read_historical_data(res_dir_path, args.num_obj)

        ref_max_seq_len = math.log2(max_sequence_length)
        if args.num_obj > 1:
            # multi objective optimization
            opt = GeneralBO(space=space,
                            num_obj=args.num_obj,
                            num_model_constr=0,
                            num_hard_constr=2,
                            num_hidden_constr=1,
                            ref_point=ref_point,
                            model_config={"optimizer": "adam", "base_model_name": "gpy", "space": space},
                            use_noise=True,
                            max_sequence_length=ref_max_seq_len
                            )
        elif args.num_obj == 1:

            opt = HEBOConstr( 
                space=space,
                num_model_constr=0,
                num_hard_constr=2,
                num_hidden_constr=1,
                max_sequence_length=ref_max_seq_len,
            )
        else:
            raise ValueError('Work with Positive Numbers Only')

        pbar = tqdm.tqdm(total=args.bo_loop)

        # 3.3 merge history data
        if len(xx) > 0 and len(yy) > 0:
            print(f'Tuning History Configurations: {xx}')
            print(f'Tuning History Objectives: {yy}')
            explored_x = pd.DataFrame.from_dict(xx)
            explored_y = np.array(yy)
            opt.observe(explored_x, explored_y)

        # 4. bo loop execution
        succeed_num = len(xx)
        rec_history_file_path = os.path.join(res_dir_path, 'rec_history.json')
        failed_num, rec_history_list = read_rec_history(rec_history_file_path)

        train_set = obtain_random_forest_train_set(rec_history_list)
        random_forest = random_forest_regressor(train_set)
        delta, continuous_right = compute_delta_and_continuous_right(rec_history_list)
        i = failed_num + succeed_num  
        pbar.update(i)
        while i < args.bo_loop:
            args.cancellation.check()
            s_time = time.time()
            rec = opt.suggest(n_suggestions=1, rf_with_thres=(random_forest, delta))
            e_time = time.time()
            rec_time = e_time - s_time

            s_time = time.time()
            y = obj(rec, gpu_nums, res_dir_path, args, min_world_size=min_world_size)
            e_time = time.time()
            run_time = e_time - s_time

            y_none = False
            if y is None:
                y_none = True
                failed_num += 1
                if i > len(para_dict): 
                    delta = round(min(0.75, max(delta + 0.05, 0.5)), 3)  # round operation is to avoid the error caused by float calculation
                    continuous_right = 0
            else:
                opt.observe(rec, y)  # update surrogate model
                succeed_num += 1
                if i > len(para_dict):  # i = len(rec_history)+1
                    continuous_right += 1
                    if continuous_right >= 5:
                        continuous_right = continuous_right - 5
                        delta = round(max(0.25, delta - 0.05), 3) 

            pbar.update(1)
            rec_history = {
                'rec': rec.to_dict(orient='records'),
                'obj': None if y_none else y.tolist(),
                'rec_time': rec_time,
                'run_time': run_time
            }
            rec_history_list.append(rec_history)
            random_forest = random_forest_regressor(obtain_random_forest_train_set(rec_history_list))

            with open(rec_history_file_path, 'w') as fp:
                json.dump(rec_history_list, fp)

            i += 1
            logging.info(f'total_tune_num: {i}, succeed_num: {succeed_num}, failed_num: {failed_num}')
            logging.info(f'For the {i}th iteration, BO time cost is {rec_time}')
            logging.info(f'For the {i}th iteration, rec config is {rec}')
            logging.info(f'For the {i}th iteration, rec obj is {y}')
            logging.info(f'After {i} iterations, best config is {opt.best_x}')
            logging.info(f'After {i} iterations, best obj is {opt.best_y}')
            logging.info(f'After {i} iterations, the threshold delta is {delta}')
            logging.info(f'After {i} iterations, the continuous right number is {continuous_right}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Script for raw data generation !!')
    parser = add_args(parser)
    arguments = parser.parse_args()
    try:
        with Cancellation() as cancellation:
            arguments.cancellation = cancellation
            main(arguments)
    except TrialCancelled:
        logging.info('Tuning cancelled after cleanup')
        raise SystemExit(130)
