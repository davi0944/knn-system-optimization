"""Build Chinese research report from actual benchmark evidence."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


def main():
    p=argparse.ArgumentParser(); p.add_argument('--results',default='results'); a=p.parse_args()
    root=Path(__file__).resolve().parent; out=root/a.results
    rows=list(csv.DictReader((out/'summary.csv').open(encoding='utf-8')))
    env=json.loads((out/'environment.json').read_text(encoding='utf-8'))
    selected=json.loads((out/'selected.json').read_text(encoding='utf-8'))
    check=json.loads((out/'verification.json').read_text(encoding='utf-8'))
    raw=[json.loads(l) for l in (out/'raw.jsonl').read_text(encoding='utf-8').splitlines()]
    ns=sorted(set(int(r['n']) for r in rows))
    labels=['direct','gram','partial','blocked_1t','tuned']
    fig,axes=plt.subplots(1,len(ns),figsize=(10,3.6),squeeze=False)
    for ax,n in zip(axes[0],ns):
        g=[next(r for r in rows if int(r['n'])==n and r['label']==l) for l in labels]
        ax.bar(labels,[float(r['median_ms']) for r in g],color=['#607d8b','#4b79a8','#3e9c93','#6fa86b','#dc8b44'])
        ax.set_yscale('log'); ax.set_title(f"N={n}, Q={raw[0]['q']}, D={raw[0]['d']}, k={raw[0]['k']}")
        ax.set_ylabel('Batch latency (ms, log scale)');ax.tick_params(axis='x',rotation=25)
        ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'latency.png',dpi=180);plt.close(fig)
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='CN',fontName='STSong-Light',fontSize=10.5,leading=17,spaceAfter=9,wordWrap='CJK'))
    styles.add(ParagraphStyle(name='CNTitle',parent=styles['CN'],fontSize=23,leading=32,alignment=TA_CENTER,spaceAfter=20))
    styles.add(ParagraphStyle(name='CNHead',parent=styles['CN'],fontSize=15,leading=22,spaceBefore=10,spaceAfter=12,textColor=colors.HexColor('#16466b')))
    story=[]; web=[]
    def para(s):
        story.append(Paragraph(html.escape(s),styles['CN']));web.append('<p>'+html.escape(s)+'</p>')
    def head(s,new=False):
        if new: story.append(PageBreak())
        story.append(Paragraph(s,styles['CNHead']));web.append('<h2>'+s+'</h2>')
    title='精确近邻检索的跨层次性能优化'
    story.append(Spacer(1,36));story.append(Paragraph(title,styles['CNTitle']));web.append('<h1>'+title+'</h1>')
    para('系统优化课程研究报告 | davi0944 | AI 辅助项目 | 2026-11-26')
    head('摘要与研究意义')
    tuned=[r for r in rows if r['label']=='tuned']
    para('精确 top-k 近邻检索广泛用于特征匹配、检索评估和科学数据分析。本项目以 CPU 上的稠密有界特征向量检索为负载，在保持全库穷举、不引入近似索引的条件下，优化距离计算、候选选择和 CPU 并行度。数据由固定种子生成，属于真实算法负载的合成数据实验，不代表生产系统实测。')
    para('在独立验证集上，最终版本相对于广播差值加完整排序基线的批次加速比为 '+ '、'.join(f"N={r['n']} 时 {float(r['speedup']):.2f} 倍" for r in tuned)+'。这些数值仅对应本机与本配置，不作跨硬件泛化。')
    para('主要贡献是提供透明的优化消融、独立数据选参验证、逐次结果校验和自动报告流程。优化思路使用已有数值计算技术，工程整合与可复现证据构成本项目的价值，不声称提出新检索算法。')
    head('1. 问题定义与研究方法',True)
    para('输入为数据库 X（N×D）、批量查询 Q（M×D）和 k。输出每个查询按平方欧氏距离升序的 k 个数据库索引与距离；计算距离相等时按数据库索引排序。使用 float64，有限元素且绝对值不超过 16。实验使用均匀分布 [-1,1]，D=128、M=128、k=10。')
    para('基线 direct 逐块广播相减、原位平方、按维求和，再稳定全排序。它已使用 NumPy 向量化，避免以解释器三重循环制造夸张基线。块大小 64 可控制基线临时数组规模。')
    para('算法优化一：利用 ||q-x||²=||q||²+||x||²-2q·x，将主要计算映射到 BLAS 矩阵乘法（gram）。数据库范数仍在每次计时调用内计算，不把预计算收益移出计时。')
    para('算法优化二：partial 使用 argpartition 选择前 k 个元素，只对候选排序。额外扫描阈值相等项以明确平局语义。整体仍遍历所有数据库向量，保持穷举检索。')
    para('内存与 CPU 层优化：blocked 按查询块计算并立即归约；threadpoolctl 在 BLAS 层控制线程，扫描 1/2/4/8。它调整软件运行时对 CPU 并行资源的使用，没有改动硬件或内核。')
    head('2. 实验设计与环境',True)
    para(f"系统：{env['platform']}；处理器标识：{env['processor']}；物理/逻辑 CPU：{env['cpu_physical']}/{env['cpu_logical']}；内存：{env['memory_gib']:.1f} GiB；Python：{env['python'].split()[0]}；NumPy：{env['numpy']}。")
    blas=env['blas'][0] if env['blas'] else {}
    para(f"BLAS：{blas.get('internal_api')} {blas.get('version')}，架构派发标识 {blas.get('architecture')}，默认线程 {blas.get('num_threads')}。CPU 完整型号、缓存与电源配置没有采集，具体硬件身份以该标识为限。环境 JSON 保存全部包版本与 CPU 亲和掩码。")
    para('调优使用 seed=100，N=4096；块 16/64/128 与线程 1/2/4/8 的组合各重复三次。按中位数选择配置，验证使用 seed=200、N=2048/8192，各五个方案、每方案七次重复。所有方案随机交错执行，每次新子进程并预热一次。默认完整实验共 106 个计时样本。')
    para(f"本次选定块大小 {selected['block']}，线程 {selected['threads']}。查询数为 128，若块大小也是 128，则验证阶段只需一个查询块；这种情况下不能把收益归因于分块缓存效果。")
    para('计时范围：输入合法性检查、范数、距离矩阵、选择排序以及结果数组。排除进程启动、生成输入和正确性参考。perf_counter 测墙钟时间，process_time 测 CPU 时间。QPS 是 M/批次墙钟时间，非在线逐条请求延迟；报告不将批次中位数称为服务 p50。')
    para('自助采样区间用各组七个独立计时样本有放回抽样 5000 次，报告中位数的 2.5%/97.5% 分位数。样本较少，区间仅为波动提示；没有统计检验或加速比的区间推断。')
    head('3. 实测结果与消融',True)
    data=[['N','方案','中位数 ms','95%区间 ms','加速比']]
    web.append('<table><tr>'+''.join('<th>'+s+'</th>' for s in data[0])+'</tr>')
    for r in rows:
        cells=[r['n'],r['label'],f"{float(r['median_ms']):.2f}",f"{float(r['ci95_low_ms']):.2f} - {float(r['ci95_high_ms']):.2f}",f"{float(r['speedup']):.2f}x"]
        data.append(cells);web.append('<tr>'+''.join('<td>'+v+'</td>' for v in cells)+'</tr>')
    web.append('</table>')
    table=Table(data,colWidths=[43,83,83,129,62],repeatRows=1)
    table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'STSong-Light'),('FONTSIZE',(0,0),(-1,-1),9),('LEADING',(0,0),(-1,-1),13),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#16466b')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f7'),colors.white]),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
    story.append(table);story.append(Spacer(1,12));story.append(Image(str(out/'latency.png'),width=460,height=166));web.append('<img src="latency.png" alt="各方案批次耗时"/>')
    head('4. 瓶颈解释与收益边界',True)
    for n in ns:
        group={r['label']:r for r in rows if int(r['n'])==n}
        a1=float(group['direct']['median_ms'])/float(group['gram']['median_ms'])
        a2=float(group['gram']['median_ms'])/float(group['partial']['median_ms'])
        a3=float(group['blocked_1t']['median_ms'])/float(group['tuned']['median_ms'])
        para(f'N={n}：Gram 相对 direct 的阶段加速 {a1:.2f} 倍；部分选择相对完整排序 {a2:.2f} 倍；同块大小下线程配置相对单线程 {a3:.2f} 倍。该分解体现各阶段端到端效果，不能将各阶段百分比直接相加。')
    para('direct 的主要临时差值数组是 B×N×D×8 字节，N=8192、B=64、D=128 时为 512 MiB。Gram 距离矩阵是 M×N×8，M=128 时为 8 MiB；此外存在输入、选择索引等数组。仅比较主要数组是 64 倍容量差，不是整个进程内存减少 64 倍的实测结论。')
    para('矩阵乘法通常能复用数据并调用优化的底层数值内核；部分选择避免对所有距离进行完整排序。实测消融支持这些改动带来的端到端改进。没有采集带宽、缓存未命中、SIMD 指令或频率计数器，因此不将具体缓存或 SIMD 效果表述为已证明的因果结论。')
    para('调优阶段最快的配置不保证在验证规模上同样最快；线程切换、同步、内存带宽和任务粒度都可能影响结果。若置信区间重叠或收益很小，应认为线程优化证据有限。不同 BLAS、异构 CPU 核、后台负载及电源策略会改变最优值，应在目标机器重新调参。')
    para('原始数据中的 lifetime_peak_mib 包括预热与后续 direct 参考，不是被测版本独立峰值；rss_mib 是参考校验后的瞬时值。两者保留供审计，不用于支持单个内核内存峰值对比。')
    head('5. 正确性验证与可复现性',True)
    para(f"基础检查 {check['checks']} 项通过，独立标量参考最大绝对距离误差 {check['max_abs_error']:.3g}。覆盖空查询、k=1、k=N、精确平局、非整块尾、平移/缩放、非法参数及非有限/超范围输入。另有 {len(raw)} 个性能 trial 在计时后核对所有查询的索引与距离，距离容差 rtol=atol=1e-10。")
    para('Gram 公式在有限精度下可能发生消去误差；即使有界输入，近似相等的距离也可能改变索引次序。本项目验证的是所测数据与明确边界样例，没有证明全部浮点输入上的等价性；没有使用形式化求解器。业务若要求近似平局的严格直接距离语义，应回退直接计算或对边界候选进行高精度复核。')
    para('环境安装：Python 3.12，python -m pip install -r requirements.txt。Windows 执行 run.ps1，Linux/macOS 执行 bash run.sh。无需管理员权限。每次写入独立 runs/时间戳 目录，依次执行验证、测量、报告。逐步运行命令及前置条件见 README。')
    para('raw.jsonl 保留每次配置、顺序、墙钟时间、CPU 时间、数据哈希与实际 BLAS 信息；selected.json 保存调优选择；summary.csv 保存聚合；environment.json 保存软件硬件环境。固定种子可重新生成输入，SHA-256 可核对生成数据，不上传大体积派生数据。')
    head('6. 相关工作、结论与 AI 披露',True)
    para('scikit-learn 的 euclidean_distances 同样使用范数与内积公式，官方文档指出其消去误差。本项目采用相同基本恒等式，并独立测量逐阶段变化，不声称在该库之上取得性能领先。')
    para('scikit-learn 的 pairwise_distances_chunked 根据工作内存逐块产生距离，说明分块归约是成熟的内存控制方法。本项目以查询块作为可调参数，但本机选择的 128 块与查询批量相等，没有验证更小块具有性能收益。')
    para('NumPy argpartition 的分区内部顺序未定义，本实现显式完成候选排序和边界平局修复。NumPy 文档说明 BLAS 可使用多线程并可由 threadpoolctl 控制。本项目提供实际调优和消融数据，而不是将线程越多视作越快。')
    para('相关工作的效果对比限于机制、复杂度和本项目基线的实测；没有对 scikit-learn/Faiss 做同机库间跑分。若需要生产选型，后续应增加真实向量集、成熟库对照、独立内存峰值测量和跨硬件验证。')
    para('结论：在受控合成检索负载上，算法表达与候选选择显著影响端到端时间；线程优化收益依赖规模与运行环境。完整代码、输入生成过程和逐次数据使结论可复查。AI 用于代码、实验组织、分析与报告编写，复现过程不依赖 AI API；提交人应阅读并理解全部成果并按课程要求披露。')
    refs=[('NumPy 1.26 Global state','https://numpy.org/doc/1.26/reference/global_state.html'),('NumPy 1.26 argpartition','https://numpy.org/doc/1.26/reference/generated/numpy.argpartition.html'),('scikit-learn euclidean_distances','https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.euclidean_distances.html'),('scikit-learn pairwise_distances_chunked','https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances_chunked.html')]
    for name,url in refs:
        story.append(Paragraph(f'<link href="{url}" color="#16466b">{name}</link>',styles['CN']))
        web.append(f'<p><a href="{url}">{name}</a></p>')
    def footer(c,d):
        c.setFont('STSong-Light',9);c.setFillColor(colors.HexColor('#697681'))
        c.drawString(44,27,'系统优化 | 精确近邻检索');c.drawRightString(550,27,str(d.page))
    SimpleDocTemplate(str(out/'report.pdf'),pagesize=(595,842),rightMargin=50,leftMargin=50,topMargin=44,bottomMargin=48,title=title,author='davi0944 (AI-assisted)').build(story,onFirstPage=footer,onLaterPages=footer)
    (out/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;max-width:1000px;margin:48px auto;color:#253746;padding:20px}h1,h2{color:#16466b}table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{width:100%}a{color:#16466b}</style>'+''.join(web)+'</html>',encoding='utf-8')
    manifest={f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob('*') if f.is_file() and '.git' not in f.parts and '__pycache__' not in f.parts and 'tmp' not in f.parts and 'runs' not in f.parts and f.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Generated',out/'report.pdf')


if __name__=='__main__':
    main()
