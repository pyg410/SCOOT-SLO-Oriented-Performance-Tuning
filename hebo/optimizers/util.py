# Copyright (C) 2020. Huawei Technologies Co., Ltd. All rights reserved.

# This program is free software; you can redistribute it and/or modify it under
# the terms of the MIT license.

# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE. See the MIT License for more details.
import numpy as np
from hebo.design_space.design_space import DesignSpace
def parse_space_from_bayesmark(api_config) -> DesignSpace:
    """
    Parse design space of bayesmark (https://github.com/uber/bayesmark)
    """
    space  = DesignSpace()
    params = []
    for param_name in api_config:
        param_conf   = api_config[param_name]
        param_type   = param_conf['type']
        param_space  = param_conf.get('space', None)
        param_range  = param_conf.get("range", None)
        param_values = param_conf.get("values", None)

        bo_param_conf = {'name' : param_name}
        if param_type == 'int': # ignore 'log' space # TODO: support log-scale int
            bo_param_conf['type'] = 'int'
            bo_param_conf['lb']   = param_range[0]
            bo_param_conf['ub']   = param_range[1]
        elif param_type == 'bool':
            bo_param_conf['type'] = 'bool'
        elif param_type in ('cat', 'ordinal'):
            bo_param_conf['type']       = 'cat'
            bo_param_conf['categories'] = list(set(param_values))
        elif param_type == 'real':
            if param_space in ('log', 'logit'):
                bo_param_conf['type'] = 'pow'
                bo_param_conf['base'] = 10
                bo_param_conf['lb']   = param_range[0]
                bo_param_conf['ub']   = param_range[1]
            else:
                bo_param_conf['type'] = 'num'
                bo_param_conf['lb']   = param_range[0]
                bo_param_conf['ub']   = param_range[1]
        else:
            assert False, "type %s not handled in API" % param_type
        params.append(bo_param_conf)
    space.parse(params)
    return space


def ensure_hard_constr(samples, max_sequence_length):
    samples = samples.apply(update_max_num_batched_tokens, axis=1, max_sequence_length=max_sequence_length)
    samples.loc[samples['max_num_batched_tokens'] < samples['max_num_seqs'], 'max_num_seqs'] = samples['max_num_batched_tokens']
    return samples


def update_max_num_batched_tokens(row, max_sequence_length=4096):
    # If enable_chunked_prefill is False, max_num_batched_tokens must be equal to or greater than max_sequence_length
    if not row['enable_chunked_prefill'] and row['max_num_batched_tokens'] < max_sequence_length:
        row['max_num_batched_tokens'] = max_sequence_length
        print(f'update_max_num_batched_tokensupdate_max_num_batched_tokens: max_sequence_length={max_sequence_length},'
              f'updated_max_num_batched_tokens={row["max_num_batched_tokens"]}')
    # Return the updated row
    return row
