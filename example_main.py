import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import utils.exp_utils as exp_utils

from controller.dynamics import ExampleDynamicsSimple

quad_params = {
    'u_max': 10.0
}

data_params = {
    'num_samples': 5,
    'Tf': 0.3,
    'x_min': torch.tensor([-10.0, -10.0]), # chosen arbitrarily
    'u_range': (torch.tensor([-0.1]), torch.tensor([0.1])), # also chosen arbitrarily
    'obs_noise_std': 0.,
    'dt': 1e-2
}

training_params = {
    'hidden_dims': [32],
    'batch_size': 128,
    'num_epochs': 20,
    'learning_rate': 4e-3,
}

open_loop_sim_params = {
    'dt': 1e-2,
    'Tref': 14.0,
    'ellipse_axes': [1, 1],
    'lemniscate_axes': [1, 0.6],
    'ref_ang_vel': np.pi / 7
}

closed_loop_sim_params = {
    'dt': 1e-2,
    'Tref': 14.0,
    'ellipse_axes': [1, 1],
    'lemniscate_axes': [1, 0.6],
    'ref_ang_vel': np.pi / 7,
    'controller_poles': np.array([0.99, 0.978, 0.98, 0.991]),
    'observer_poles': np.array([0.45, 0.55, 0.4, 0.5]),
    'obs_noise_std': 1e-3,
    'u_noise_std': torch.tensor([1e-2, 1e-3]),
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action="store_true")
    parser.add_argument('--eval_open_loop', action="store_true")
    parser.add_argument('--eval_closed_loop', action="store_true")
    parser.add_argument('--num_models', type=int, default=1)
    args = parser.parse_args()
    
    # DEBUG:
    args.eval_open_loop = True

    # Train models
    if args.train:
        os.makedirs('./models/', exist_ok=True)
        for seed in range(args.num_models):
            exp_utils.train_models_example(seed, quad_params, data_params, training_params)
        print('')

    ########################
    # Open-loop evaluation #
    ########################
    if args.eval_open_loop:
        os.makedirs('./results/open-loop/', exist_ok=True)
        print('-'*10, 'Open-loop evaluation', '-'*10)

        # On nominal flat maps
        exp_utils.eval_open_loop_example('nominal', None, quad_params, open_loop_sim_params, ref_dim=10, eight_dim=4)

        # On true flat maps
        # class TrueResidualWrapper(nn.Module):
        #     def __init__(self, quad_params):
        #         super().__init__()
        #         self.true_dynamics = PlanarQuadDynamicsWithDrag(**quad_params)

        #     def forward(self, x):
        #         res = torch.cat((torch.zeros_like(x), torch.zeros_like(x[..., :2])), dim=-1)
        #         res[..., 2:4] += self.true_dynamics.drag(
        #             torch.cat((x, torch.zeros_like(x[..., :2])), dim=-1)
        #         )
        #         return res

        # exp_utils.eval_open_loop(
        #     'true', TrueResidualWrapper(quad_params), quad_params, open_loop_sim_params
        # )

        # On learned residual models
        for seed in range(args.num_models):
            model_path = f'models/residual_model_example_{seed}.pth'
            residual_model = exp_utils.load_model(model_path, training_params, substate_dim=2, state_dim=2)
            exp_utils.eval_open_loop_example(f'learned_{seed}', residual_model, quad_params, open_loop_sim_params, ref_dim=10, eight_dim=4)

    # Closed-loop evaluation
    # if args.eval_closed_loop:
    #     os.makedirs('./results/closed-loop/', exist_ok=True)
    #     print('-'*10, 'Closed-loop evaluation', '-'*10)
    #     for seed in range(args.num_models):
    #         exp_utils.eval_closed_loop(
    #             seed,
    #             f'models/residual_model_{seed}.pth',
    #             quad_params,
    #             training_params,
    #             closed_loop_sim_params
    #         )
