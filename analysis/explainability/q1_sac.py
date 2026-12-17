"""Q1 for SAC: actor-output and twin-critic permutation sensitivity."""
import numpy as np
import pandas as pd
import torch
from .q1_base import PermutationSensitivity

class SACPolicyExplainer(PermutationSensitivity):
    def __init__(self, model, feature_names, **kwargs):
        super().__init__(feature_names, **kwargs)
        self.model=model
        self.model.policy.set_training_mode(False)

    def _outputs(self,x):
        tensor,_ = self.model.policy.obs_to_tensor(np.asarray(x,dtype=np.float32))
        with torch.no_grad():
            action=self.model.policy.actor(tensor)
            q1,q2=self.model.policy.critic(tensor,action)
        return action.cpu().numpy(),q1.cpu().numpy().reshape(-1),q2.cpu().numpy().reshape(-1)

    def explain(self,observations):
        x=self._sample(observations)
        a0,q10,q20=self._outputs(x)
        rows=[]
        for name,xp in self._permutations(x):
            a,q1,q2=self._outputs(xp)
            rows.append({"algorithm":"SAC","feature":name,
                "mean_actor_action_change":float(self._delta(a,a0).mean()),
                "mean_absolute_critic1_change":float(np.abs(q1-q10).mean()),
                "mean_absolute_critic2_change":float(np.abs(q2-q20).mean()),
                "n_observations":len(x),"method":"permutation_actor_twin_critic_sensitivity"})
        return pd.DataFrame(rows).sort_values("mean_actor_action_change",ascending=False).reset_index(drop=True)
