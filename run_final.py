"""一键启动论文对比实验（表3）和消融实验（表4）。

- 自动检测 GPU（有 CUDA 就用 cuda:0，否则 CPU）
- 5 个种子（42/52/62/72/82），配对实验同种子
- 3000 epoch，每个 job 完成立即保存 results.json
- 中断后重跑同一条命令自动续跑
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 最优超参数（从敏感性分析图读出）
# k=9, F=17, tau_s=0.43

# 只跑 3.5（表3对比）和 3.6（表4消融），跳过 3.7 超参数实验
cmd = [
    sys.executable, '-u', str(ROOT / 'run_paper.py'),
    '--section', '3.5,3.6',
    '--dataset', 'both',
    '--epochs', '3000',
    '--output', str(ROOT / 'results/paper_final'),
    '--seeds', '42', '52', '62', '72', '82',
]
print('启动命令:', ' '.join(cmd))
subprocess.run(cmd, cwd=ROOT, check=True)
