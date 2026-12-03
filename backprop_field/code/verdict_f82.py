"""verdict_f82.py -- [82nd card] mechanical verdict on bench_h2h_speed.json.

Pre-registered criteria (docs/05 82nd, locked 2026-12-03 before data):
- main1 speed: F-a_ms / SGWN_ms per z; >=1.25 SGWN-faster bucket;
  <=0.80 F-a-faster bucket; else same-tier
- main2 params: SGWN/F-a < 0.25 small-model confirmed; >=1.0 not small;
  else slightly-small
- main3 spec-vs-measured: |official 17.0ms - our net-only| / official
  <= 0.20 reproducible; else not-reproducible
"""
import json
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CODE_DIR, os.pardir, 'data')

SRC = os.path.join(DATA_DIR, 'bench_h2h_speed.json')
DST = os.path.join(DATA_DIR, 'verdict_f82.json')

OFFICIAL_ENCODER_MS = 17.035  # their benchmark, same A6000, 4K single-G
SPEED_BUCKETS = (1.25, 0.80)
PARAMS_BUCKETS = (0.25, 1.0)
REPRO_TOL = 0.20


def main():
    d = json.load(open(SRC, encoding='utf-8'))
    ms = {m['name']: m for m in d['models']}

    # main 1: same-ring speed
    ratios = {}
    for kz in ('z100', 'z150'):
        fa = ms['fa']['forward_ms'][kz]['mean_ms']
        sg = ms['sgwn']['forward_ms'][kz]['mean_ms']
        ratios[kz] = fa / sg
    r_min = min(ratios.values())
    if r_min >= SPEED_BUCKETS[0]:
        v1, b1 = True, 'sgwn_faster'
    elif r_min <= SPEED_BUCKETS[1]:
        v1, b1 = True, 'fa_faster'
    else:
        v1, b1 = True, 'same_tier'
    v1 = ratios  # keep raw ratios; bucket below

    # main 2: params
    p_fa = ms['fa']['params']
    p_sg = ms['sgwn']['params']
    pr = p_sg / p_fa
    if pr < PARAMS_BUCKETS[0]:
        b2 = 'small_model_confirmed'
    elif pr >= PARAMS_BUCKETS[1]:
        b2 = 'not_small'
    else:
        b2 = 'slightly_small'
    v2 = {'params_fa': p_fa, 'params_sgwn': p_sg, 'ratio': pr}

    # main 3: spec vs measured (net-only mean over z)
    net = ms['sgwn']['extra']['sgwn_net_only_ms']
    net_mean = sum(v['mean_ms'] for v in net.values()) / len(net)
    dev = abs(net_mean - OFFICIAL_ENCODER_MS) / OFFICIAL_ENCODER_MS
    b3 = 'official_speed_reproducible' if dev <= REPRO_TOL \
        else 'official_speed_not_reproducible'
    v3 = {'official_encoder_ms': OFFICIAL_ENCODER_MS,
          'our_net_only_mean_ms': net_mean, 'rel_dev': dev}

    # f81 reference (registered, not bucketed)
    ref = {'f81_forward_ms': ms['f81_deepband']['forward_ms'],
           'f81_params': ms['f81_deepband']['params']}

    out = {
        'tag': 'verdict_f82',
        'card': '82nd',
        'date': '2026-12-03',
        'main1': {'ratios_fa_over_sgwn': ratios, 'min_ratio': r_min,
                  'bucket': b1},
        'main2': v2 | {'bucket': b2},
        'main3': v3 | {'bucket': b3},
        'f81_reference': ref,
        'source': 'bench_h2h_speed.json',
    }
    with open(DST, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
