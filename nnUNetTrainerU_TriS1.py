from nnunetv2.training.nnUNetTrainer.nnUNetTrainer1 import nnUNetTrainer1
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
from nnunetv2.nets.U_TriS_3d1 import get_u_tris_3d_from_plans
from nnunetv2.nets.U_TriS_2d1 import get_u_tris_2d_from_plans

class nnUNetTrainerU_TriS1(nnUNetTrainer1):
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 2:
            model = get_u_tris_2d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision)
        elif len(configuration_manager.patch_size) == 3:
            model = get_u_tris_3d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision)
        else:
            raise NotImplementedError("Only 2D and 3D models are supported")

        model_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        params_in_millions = model_total_params / 1e6
        print(f"Total parameters: {model_total_params:,}")
        print(f"Parameters in millions (M): {params_in_millions:.2f}M")
        print("U_TriS: {}".format(model))

        return model
