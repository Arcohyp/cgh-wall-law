#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_geo_follow.py — 生成篇一「换几何·网络跟墙走」精简注入版 verdict_geo_follow.json

从实验服务器 docs/113/114 的判决与扫描数据提取正文/图 9 引用内容
（白名单规则：博客 prov 引用必进 repo，只进精简注入版；
全量留实验服务器 /mnt/sda/chengxirun/hologram_task/expanded_work/backprop_field_encoding/data/）。

用法：在 repo 根目录
  python blog/gen_geo_follow.py <数据目录>
目录内需含：verdict_geo_netbehavior.json / geo_scan_a_s42.json / geo_scan_a_s123.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'verdict_geo_follow.json')
SRC = '实验服务器 expanded_work/backprop_field_encoding/data/（docs/113/114）'


def main():
    src_dir = sys.argv[1] if len(sys.argv) > 1 else '../tmp_verdicts'
    ld = lambda n: json.load(open(os.path.join(src_dir, n), encoding='utf-8'))

    verdict = ld('verdict_geo_netbehavior.json')
    a42 = ld('geo_scan_a_s42.json')
    a123 = ld('geo_scan_a_s123.json')

    nb = verdict['NB1_NB2']
    # A 臂崖区单步跃升（两 seed 求均值，供正文引用）
    def step_up(d):
        rows = sorted(d['rows'], key=lambda r: r['z'])
        best = max(((rows[i + 1]['em_mean'] - rows[i]['em_mean'], rows[i]['z'], rows[i + 1]['z'])
                    for i in range(len(rows) - 1)), key=lambda t: t[0])
        return best  # (delta, z_from, z_to)

    s42_step, s123_step = step_up(a42), step_up(a123)

    # docs/115/116（12-22）：p/4 第二倍频程 + B 臂判死
    p4 = ld('verdict_geo_p4.json')
    bs = ld('verdict_geo_b_settle.json')
    p4_42, p4_123 = ld('geo_scan_p4_s42.json'), ld('geo_scan_p4_s123.json')
    p4_step42, p4_step123 = step_up(p4_42), step_up(p4_123)

    out = {
        'card': 'docs/113/114 换几何 II（精简注入版，gen_geo_follow.py 提取）',
        'judgment_code': verdict['judgment_code'],
        'source': SRC,
        'arm_a': {
            'geometry': 'p 3.6→1.8 µm（孔径不变，m 3840→7680），q* 49,766→24,883',
            'pred_z_wall_mm': verdict['arms']['a']['pred_z_wall'],
            'onset_per_seed_mm': [r['onset'] for r in verdict['arms']['a']['runs']],
            'onset_spread_mm': nb['a']['onset_spread'],
            'abs_dev_mm': nb['a']['abs_dev_from_pred'],
            'p99_inband': [round(r['p99_inband'], 4) for r in verdict['arms']['a']['runs']],
            'cliff_step_db_per_seed': {'s42': round(s42_step[0], 1), 's123': round(s123_step[0], 1)},
            'cliff_step_where_mm': [s42_step[1], s42_step[2]],
        },
        'arm_b': {
            'geometry': 'L 13.824→27.648 mm（p 不变，m 7680），q*→99,533',
            'pred_z_wall_mm': verdict['arms']['b']['pred_z_wall'],
            'onset_per_seed_mm': [r['onset'] for r in verdict['arms']['b']['runs']],
            'onset_spread_mm': round(nb['b']['onset_spread'], 1),
            'note': '规则退化（阈值随离散度膨胀）：悬崖软化为 seed 相关缓坡，nuc 判词=未决；s123 的 150 为扫描窗下沿（上界）',
            'p99_inband': [round(r['p99_inband'], 4) for r in verdict['arms']['b']['runs']],
        },
        'curves_a': {
            'note': '图 9 曲线：A 臂两 seed 逐点（z, em_mean），10 图 em 口径',
            's42': [[r['z'], round(r['em_mean'], 3)] for r in sorted(a42['rows'], key=lambda r: r['z'])],
            's123': [[r['z'], round(r['em_mean'], 3)] for r in sorted(a123['rows'], key=lambda r: r['z'])],
        },
        'arm_p4': {
            'card': 'docs/115（p/4 第二倍频程）',
            'judgment_code': p4['judgment_code'],
            'geometry': 'p 1.8→0.9 µm（孔径不变，m 15360），q* 24,883→12,442',
            'pred_z_wall_mm': p4['P1']['pred'],
            'onset_per_seed_mm': [r['onset'] for r in p4['P0']['runs']],
            'onset_spread_mm': p4['P1']['spread'],
            'abs_dev_mm': p4['P1']['abs_dev'],
            'transition_mm_per_seed': [r['transition_mm'] for r in p4['P0']['runs']],
            'cliff_step_db_per_seed': {'s42': round(p4_step42[0], 1), 's123': round(p4_step123[0], 1)},
            'p99_inband': [round(v, 4) for v in p4['P2']['p99_inband']],
        },
        'b_settle': {
            'card': 'docs/116（B 臂判死）',
            'judgment_code': bs['judgment_code'],
            'pred_z_wall_mm': bs['S1']['pred'],
            'onset_mean_mm': round(bs['S1']['onset_mean'], 1),
            'onset_spread_mm': round(bs['S1']['spread'], 1),
            'abs_dev_mm': round(bs['S1']['abs_dev'], 1),
            'threshold_mm': bs['S1']['threshold'],
            'no_hard_cliff': not bs['S2']['hard'],
            'max_step_db_overall': max(d['max_step_db'] for d in bs['S2']['detail'] if d['max_step_db'] is not None),
            'soft_evidence_seeds': bs['S2']['soft_evidence_seeds'],
            'soft_pts_per_seed': {str(d['seed']): d['soft_run_pts_below_wall'] for d in bs['S2']['detail']},
            'transition_mm_per_seed': {str(d['seed']): d['transition_mm'] for d in bs['S2']['detail']},
            'max_step_db_per_seed': {str(d['seed']): (round(d['max_step_db'], 2) if d['max_step_db'] is not None else None) for d in bs['S2']['detail']},
            's2026_never_25': any(d['max_step_db'] is None and d['transition_mm'] is None for d in bs['S2']['detail']),
            'p99_inband': [round(v, 3) for v in bs['S3']['p99_inband']],
            'note': '4 seed onset 均值 179.6、离散 92.7、无一家出现悬崖；s2026 全程未达 25 dB（聚合以 verdict 为准）',
        },
        'curves_p4': {
            'note': '图 9 曲线：p/4 两 seed 逐点（z, em_mean），10 图 em 口径',
            's42': [[r['z'], round(r['em_mean'], 3)] for r in sorted(p4_42['rows'], key=lambda r: r['z'])],
            's123': [[r['z'], round(r['em_mean'], 3)] for r in sorted(p4_123['rows'], key=lambda r: r['z'])],
        },
    }
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('written', OUT)
    print('  A onsets', out['arm_a']['onset_per_seed_mm'], 'step', out['arm_a']['cliff_step_db_per_seed'],
          'p99', out['arm_a']['p99_inband'])
    print('  B onsets', out['arm_b']['onset_per_seed_mm'], 'spread', out['arm_b']['onset_spread_mm'])
    print('  p4', out['arm_p4']['judgment_code'], 'onsets', out['arm_p4']['onset_per_seed_mm'],
          'step', out['arm_p4']['cliff_step_db_per_seed'])
    print('  b_settle', out['b_settle']['judgment_code'], 'mean', out['b_settle']['onset_mean_mm'],
          'spread', out['b_settle']['onset_spread_mm'], 'soft_pts', out['b_settle']['soft_pts_per_seed'])


if __name__ == '__main__':
    main()
