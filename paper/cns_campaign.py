"""The CNS campaign: 500 samples of the BlueSky/CDaRR simulator, 1e5 encounters each, chosen by max straddle.

Needs BlueSkyCDaRR (https://github.com/fazlurnu/CDaRR). Writes results/cns_campaign/campaign/store.jsonl (resumes
from it) and run.json; data/cns_samples.jsonl is the store of the paper's run.

    python cns_campaign.py
"""

from mvlse import run_lse

import common
import config
import sim


def campaign_body(path):
    result = run_lse(
        config.SPACE,
        sim.blackbox(with_se=config.CAMPAIGN["with_se"]),
        threshold=config.TAU,
        max_evaluations=config.CAMPAIGN["max_evaluations"],
        n_init_per_category=config.CAMPAIGN["n_init_per_category"],
        n_candidates_per_category=config.CAMPAIGN["n_candidates_per_category"],
        store=path / "store.jsonl",
        **config.LSE,
    )
    print(result.summary())
    return common.lse_outcome(result)


if __name__ == "__main__":
    args = common.parser(__doc__.splitlines()[0]).parse_args()
    common.run_logged("cns_campaign", "campaign", config.CAMPAIGN, args.allow_dirty, campaign_body)
