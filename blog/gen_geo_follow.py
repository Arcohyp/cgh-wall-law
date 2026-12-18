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
    }
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print('written', OUT)
    print('  A onsets', out['arm_a']['onset_per_seed_mm'], 'step', out['arm_a']['cliff_step_db_per_seed'],
          'p99', out['arm_a']['p99_inband'])
    print('  B onsets', out['arm_b']['onset_per_seed_mm'], 'spread', out['arm_b']['onset_spread_mm'])


if __name__ == '__main__':
    main()
