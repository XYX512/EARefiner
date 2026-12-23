import torch
import random
import argparse
import numpy as np
from Processor import *
from pathlib import Path
 
parser = argparse.ArgumentParser()
parser.add_argument('--dataset',        type=str,        default='sdd',        
                    help='eth, hotel, univ, zara1, zara2, sdd')
parser.add_argument('--phase',          type=str,        default='test',      
                    help='Set this value to train \ test')
parser.add_argument('--ifDiffusion',    type=bool,       default=True,         
                    help='Whether to use diffusion model to refine')
parser.add_argument('--sample_approach',type=str,        default='dpm-solver', 
                    help='Set this value to ddim \ dpm-solver')
parser.add_argument('--sample_step',    type=int,        default=5,            
                    help='The step of sample')
parser.add_argument('--hidden_size',    type=int,        default=128,          
                    help='The size of net hidden state')
parser.add_argument('--std_scale',      type=float,      default=1/20,         
                    help='Noise scaling coefficient')
parser.add_argument('--t_start',        type=float,      default=1.0,          
                    help='DPM sampling start time step')
###############################################################################################################################
parser.add_argument('--gpu',            type=str,        default='0',          help='Specify the GPU to run the code.')
parser.add_argument('--obs_len',        type=int,        default=8,            help='The length of the observation trajectory')
parser.add_argument('--pred_len',       type=int,        default=12,           help='The length of the predicted trajectory')
parser.add_argument('--batch_size',     type=int,        default=128,          help='Batch size')
parser.add_argument('--num_epochs',     type=int,        default=1000,         help='Number of epochs')
###############################################################################################################################
parser.add_argument('--use_lrschd',     type=bool,       default=True,         help='Whether to use a fixed learning rate.')
parser.add_argument('--lr',             type=float,      default=5e-4,         help='Learning rate')
parser.add_argument('--clip_grad',      type=float,      default=None,         help='Gadient clipping')
parser.add_argument("--eta_min",        type=float,      default=3e-6,         help='Min learning rate')
parser.add_argument('--momentum',       type=float,      default=0.9,          help='Momentum of lr')
parser.add_argument('--weight_decay',   type=float,      default=0.0001,       help='Weight_decay on l2 reg')
parser.add_argument('--milestones',     type=int,        default=[50, 100],    help='Number of steps to drop the lr')
args = parser.parse_args()

def prepare_seed(rand_seed):
	np.random.seed(rand_seed)
	random.seed(rand_seed)
	torch.manual_seed(rand_seed)
	torch.cuda.manual_seed_all(rand_seed)

if __name__ == '__main__':
    prepare_seed(0)
    args.data_dir = './dataset/' + args.dataset
    args.basemodel_dir = './checkpoints/' + args.dataset + '/'
    Path(args.basemodel_dir).mkdir(parents=True, exist_ok=True)
    print(f"Base model dir: {args.basemodel_dir}")
    if args.ifDiffusion:
        if args.use_lrschd:
            args.diffmodel_dir = args.basemodel_dir + 'dim_' + str(args.hidden_size) + \
                                '_coslr_' + format(args.lr, '.0e').replace('e-0', 'e-').replace('e+0', 'e') + '/'
        else:
            args.diffmodel_dir = args.basemodel_dir + 'dim_' + str(args.hidden_size) + \
                                '_fixlr_' + format(args.lr, '.0e').replace('e-0', 'e-').replace('e+0', 'e') + '/'
        Path(args.diffmodel_dir).mkdir(parents=True, exist_ok=True)
        print(f"Diffusion model dir: {args.diffmodel_dir}")
    processor = Processor(args)
    if args.phase == 'train':
        processor.playtrain()
    else:
        processor.playtest()