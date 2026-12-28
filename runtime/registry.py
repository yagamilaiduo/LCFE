from model import LCFE
from baselines.cir import CIR
from baselines.dso import DSO
from baselines.lac import LAC
from baselines.osc import OSC
from baselines.benchmark import Benchmark
from baselines.single_rl import SingleRL

FACTORY = {
    'LCFE': LCFE,
    'CIR': CIR,
    'LAC': LAC,
    'DSO': DSO,
    'OSC': OSC,
    'Benchmark': Benchmark,
    'single_RL': SingleRL,
}
