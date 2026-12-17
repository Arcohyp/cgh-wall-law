#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_delivery_notes.py — 生成篇二「三条被否掉的近路」精简注入版 verdict_delivery_notes.json

从实验服务器四份全量判决 JSON 提取正文引用数字（白名单规则：博客 prov 引用的数据必进 repo，
但只进精简注入版；全量版本留实验服务器 /mnt/sdb/chengxirun/repo_export/cgh-wall-law/blog/data/）。

用法：在 repo 根目录
  python blog/gen_delivery_notes.py <全量JSON目录>
目录内需含：verdict_fa_smooth.json / verdict_fa_smooth_v2.json /
           verdict_sgwn_route.json / verdict_capscan.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'verdict_delivery_notes.json')
SRC = '实验服务器 /mnt/sdb/chengxirun/repo_export/cgh-wall-law/blog/data/'


def main():
    src_dir = sys.argv[1] if len(sys.argv) > 1 else '../tmp_verdicts'
    ld = lambda n: json.load(open(os.path.join(src_dir, n), encoding='utf-8'))

    v1 = ld('verdict_fa_smooth.json')
    s47 = v1['H1']['per_seed']['47']
    v2 = ld('verdict_fa_smooth_v2.json')
    sg = ld('verdict_sgwn_route.json')
    cap = ld('verdict_capscan.json')

    # 容量扫描：n1=4 → n1=16 的同 seed(47) 对比
    cap_runs = {(r['n1'], r['seed']): r for r in cap['runs']}
    lo, hi = cap_runs[(4, 47)], cap_runs[(16, 47)]

    per_wl = {}
    for w in sg['per_wavelength']:
        plat = [s for s in w['G3']['sub_segments'] if s['replaced'] == 'fa'][0]
        per_wl[str(w['wl_nm'])] = {
            'g1_stable_delta_db': w['G1']['delta_db'],
            'z_star_sgwn': w['G2']['z_star_sgwn'],
            'whole_route_gain_db': w['G3']['mean_gain_db'],
            'platform_segment': plat['range'],
            'platform_delta_db': plat['delta_db'],
        }

    notes = {
        'card': '篇二 03 节「三条被否掉的近路」精简注入版（gen_delivery_notes.py 从全量判决提取）',
        'fa_smooth_v1': {
            'source': SRC + 'verdict_fa_smooth.json（docs/98/99，λ=0.01 z 平滑，3 seed）',
            'seeds': v1['H0']['total'], 'hits': len(v1['H1']['partial_pass_seeds']),
            'hit_seed': v1['H1']['partial_pass_seeds'][0],
            's47': {
                'recovery_min_db': s47['min_db'],
                'max_adjacent_drop_db': s47['max_adjacent_drop_db'],
                'platform_delta_vs_fa_original_db': v1['H2']['per_seed']['47']['delta_vs_fa_db'],
            },
        },
        'fa_smooth_v2': {
            'source': SRC + 'verdict_fa_smooth_v2.json（docs/100/101，恢复段口径选模，4 seed）',
            'seeds': v2['H1']['denominator'], 'hits': v2['H1']['hits'],
            'hit_seed': v2['H1']['pass_seeds'][0],
            'note': 'v1 1/3 与 v2 1/4 统计不可区分——「选模口径错位是主因」假说未获支持，s47 型解为低概率盆地',
        },
        'sgwn_route': {
            'source': SRC + 'verdict_sgwn_route.json（docs/96/97，三波长带内路由验证）',
            'per_wavelength': per_wl,
            'note': 'SGWN 稳定段更高且更早，但整段路由增益几乎全部落在基线震荡缺口段；平台段基本平手',
        },
        'capacity_scan': {
            'source': SRC + 'verdict_capscan.json（docs/94/95，n1 加宽轴）',
            'params_lo': lo['deep']['params'], 'params_hi': hi['deep']['params'],
            'ratio': round(hi['deep']['params'] / lo['deep']['params'], 1),
            'deep_mean_lo_db': lo['deep']['mean'], 'deep_mean_hi_db': hi['deep']['mean'],
            'delta_db': round(hi['deep']['mean'] - lo['deep']['mean'], 2),
            'note': '同 seed 加宽 6.7 倍深区只动 0.06 dB——撞墙是架构形态问题，不是参数量问题',
        },
    }
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(notes, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('written', OUT)
    print('  v1 %d/%d s47 min=%.2f drop=%.2f plat=%+.2f | v2 %d/%d | capscan %d->%d (x%.1f) %+.2f dB' % (
        notes['fa_smooth_v1']['hits'], notes['fa_smooth_v1']['seeds'],
        s47['min_db'], s47['max_adjacent_drop_db'], v1['H2']['per_seed']['47']['delta_vs_fa_db'],
        notes['fa_smooth_v2']['hits'], notes['fa_smooth_v2']['seeds'],
        lo['deep']['params'], hi['deep']['params'], notes['capacity_scan']['ratio'],
        notes['capacity_scan']['delta_db']))
    for wl, w in per_wl.items():
        print('  sgwn %s: G1 %+.2f whole %+.2f platform %+.2f' % (
            wl, w['g1_stable_delta_db'], w['whole_route_gain_db'], w['platform_delta_db']))


if __name__ == '__main__':
    main()
