import torch
import random
from torch.distributions.categorical import Categorical


class CategoricalMasked(Categorical):
    def __init__(self, probs=None, logits=None, validate_args=None, masks=[]):
        self.masks = masks
        self.device = torch.device("cuda")
        if len(self.masks) == 0:
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)
        else:
            self.masks = masks.type(torch.BoolTensor).to(self.device)
            logits = torch.where(self.masks == False, logits, torch.tensor(-1e8).to(self.device))
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)

    def entropy(self):
        if len(self.masks) == 0:
            return super(CategoricalMasked, self).entropy()
        p_log_p = self.logits * self.probs
        p_log_p = torch.where(self.masks == False, p_log_p, torch.tensor(0.0).to(self.device))
        return -p_log_p.sum(-1)


def input_integret(observation, args):
    [city_demand, city_supply, decision_mask, time] = observation
    x_local = []
    for i in range(args.city_num):
        city_demand_local = city_demand[:, args.city_line_name[i]].reshape(1, args.demand_forward_steps * len(args.city_line_name[i]))
        city_supply_local1 = city_supply[:, args.city_line_name[i]]
        city_supply_local2 = city_supply[:,
                             list(range(args.line_num + args.supply_forward_steps * i, args.line_num + args.supply_forward_steps * (i + 1)))]
        city_supply_local = torch.cat((city_supply_local1, city_supply_local2), dim=1)
        x_local.append(torch.cat([city_demand_local, city_supply_local, time], dim=1))
    city_demand = city_demand.reshape(1, args.demand_forward_steps * args.line_num)
    x = torch.cat([city_demand, city_supply, time], dim=1)

    return x, x_local, decision_mask


def get_action(logits, decision_mask, args, device, greedy=False):
    split_criteria = []
    for i in range(args.city_num):
        for j in range(args.decision_width[i]):
            split_criteria.append(args.num_actions_to_choose[i] + 1)
    split_logits = torch.split(logits, split_criteria, dim=1)
    multi_categoricals = [CategoricalMasked(logits=logits, masks=decision_mask[i]) for logits, i in zip(split_logits, range(args.decision_drivers))]
    if greedy == False:
        action = torch.stack([categorical.sample() for categorical in multi_categoricals])
    else:
        action = torch.ones(args.decision_drivers, dtype=torch.int).to(device)
        for category, i in zip(multi_categoricals, range(args.decision_drivers)):
            action[i] = torch.argmax(torch.squeeze(category.probs))

    logprobs = []
    entropys = []
    counter = 0
    for i in range(args.city_num):
        logprobs.append(torch.stack([categorical.log_prob(a) for a, categorical in zip(
            action[counter:counter + args.decision_width[i]], multi_categoricals[counter:counter + args.decision_width[i]])]).sum(0))
        entropys.append(torch.stack([categorical.entropy() for categorical in multi_categoricals[counter:counter + args.decision_width[i]]]).sum(0))
        counter += args.decision_width[i]

    print("logits", logits)
    print("action", action)
    return torch.squeeze(action).cpu().detach().numpy(), logprobs, entropys
