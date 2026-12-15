"""Evaluate missing routing strategies using both online-data experiment protocols."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
GROUPS = {"six_token": "qwen-six-2000-token-final", "three_cny": "ladder-qwen25-pro-cny-final"}
PENALTIES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
WEIGHTS = (0.01, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 1.0)
LENGTH, LENGTH_Q = "length_reserve_rule", "length_reserve_guided_dqn"
TEXT, TEXT_Q = "text_token_rule", "text_rule_guided_dqn"
RESERVE_Q, DQN_3 = "reserve_text_dqn", "dqn_3_features"


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")


def source_gpu_trainer(project, group, output):
    """Reuse the archived CUDA trainer and slice only the network's input."""
    source = (project/"gpu_dqn.py").read_text(encoding="utf-8")
    check = "        if self.context.shape[1] + 2 != self.state_dim:"
    assert source.count(check) == 1
    source = source.replace(check, "        self.context = self.context[:, :1].contiguous()\n"+check)
    full = ('agent.act(obs, info["action_mask"], 0.0)' if group == "six_token" else
            'greedy_action(agent, obs, info["action_mask"])')
    assert source.count(full) == 1
    source = source.replace(full, full.replace("obs,", "obs[:3],"))
    trainer_file = output/"gpu_dqn_3_features.py"
    trainer_file.write_text(source, encoding="utf-8")
    module = ModuleType("gpu_dqn_3_features")
    exec(compile(source, str(trainer_file), "exec"), module.__dict__)
    return module.train_gpu


def fit_length(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x = [[len(row.question["question"])] for row in rows]
    scaler = StandardScaler()
    features = scaler.fit_transform(x)
    estimators = []
    for labels in zip(*(row.rewards for row in rows), strict=True):
        if len(set(labels)) == 1:
            estimators.append(float(labels[0]))
        else:
            estimator = LogisticRegression(solver="liblinear", random_state=0, max_iter=500)
            estimators.append(estimator.fit(features, labels))
    return dict(scaler=scaler, models=estimators)


def with_length(rows, model):
    features = model["scaler"].transform([[len(row.question["question"])] for row in rows])
    predictions = zip(*([clf]*len(rows) if isinstance(clf, float) else
                        clf.predict_proba(features)[:, 1].tolist() for clf in model["models"]), strict=True)
    return [replace(row, probabilities=(*row.probabilities, *values))
            for row, values in zip(rows, predictions, strict=True)]


def guided(env, feature_count, kind, penalty=0.0, weight=0.0, agent=None):
    length_offset = 3 + feature_count

    def choose(obs, info, _rng):
        pool = info["affordable"] if kind == "text" else (info["feasible"] or info["affordable"])
        if not pool:
            return info["skip"]
        offsets = 3 if kind == "text" else length_offset
        q = None if agent is None else agent.q_values(
            (*obs[:length_offset], *obs[length_offset+env.skip:])).tolist()
        if q is not None:
            low, high = min(q[i] for i in pool), max(q[i] for i in pool)
        def rank(i):
            upper = info["upper_costs"][i]
            if kind == "reserve_q":
                return q[i], -upper, -i
            score = obs[offsets+i] - penalty * upper/env.reference
            if q is not None and high > low:
                score += weight*(q[i]-low)/(high-low)
            return score, -upper, -i
        return max(pool, key=rank)

    return choose


def make_basic_policy(agent):
    def choose(obs, info, _rng):
        return agent.act(obs[:3], info["action_mask"], 0.0)
    return choose


def audit_events(rows, env, metrics, trace):
    for i, (row, event) in enumerate(zip(rows, trace, strict=True)):
        episode, offset = divmod(i, env.episode_length)
        if offset == 0:
            remaining = env.budget
        action = event["action"]
        assert (event["id"], event["episode"]) == (row.question["id"], episode)
        assert 0 <= action <= env.skip
        if action == env.skip:
            cost, reward = 0, 0
        else:
            cost, reward = row.fees[action], row.rewards[action]
            assert 0 <= cost <= row.upper_costs[action] <= remaining
        remaining -= cost
        assert (event[env.spend_key], event["reward"], event[env.balance_key]) == (cost, reward, remaining)
    assert metrics["correct"] == sum(event["reward"] for event in trace)
    assert metrics[env.spend_key] == sum(event[env.spend_key] for event in trace)


class Experiment:
    def __init__(self, group):
        self.group = group
        self.tokens = group == "six_token"
        self.project = WORK/GROUPS[group]
        self.output = HERE/group
        self.output.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(self.project))
        import joblib
        import run_experiment as base
        import protocol as files
        from predictors import predict_from_model, with_predictions
        import budget_replay

        self.joblib, self.base, self.files = joblib, base, files
        self.predict, self.with_predictions = predict_from_model, with_predictions
        self.make_rows = budget_replay.make_token_rows if self.tokens else budget_replay.make_rows
        self.plan = files.load_plan() if self.tokens else files.read_plan()
        self.protocol = base.load_protocol(self.plan)
        self.protocol_sha = files.digest(base.PROTOCOL)
        self.env = base.environment(self.protocol)
        self.seeds = tuple(self.protocol["seeds"])
        self.text_dir = base.POLICIES/"text_dqn"
        self.text_model = joblib.load(self.text_dir/"predictor.joblib")
        self.text_agents = base.load_agents(self.text_dir, self.protocol, "cpu")
        self.package_hashes = self.read(self.project/"package_manifest.json")["sha256"]
        if self.tokens:
            import run_length_guided
            self.length_ref = run_length_guided
            self.text_penalty = self.protocol["text_penalty"]
        else:
            from tuning_features import transform
            self.transform = transform
            self.archive = WORK/"ladder-qwen25-pro-cny-dqn-tuned/artifacts/experiment"
            self.archive_config = self.read(self.archive/"frozen.json")
            prior = self.archive_config["protocol"]
            self.text_penalty = prior["text_penalty"]
            for key in ("models", "episode_length", "budget_per_episode_micro", "reference_micro",
                        "output_token_reservations", "seeds"):
                assert prior[key] == self.protocol[key], key
            assert self.archive_config["test_sha256"] == self.plan["splits"]["test"]["sha256"]

    @staticmethod
    def read(path):
        return json.loads(path.read_bytes())

    def data(self, split):
        if self.tokens:
            freeze = dict(frozen_sha256=self.protocol["source_freeze_sha256"]) if split == "test" else {}
            raw, digest = self.files.load_split(split, self.plan, **freeze)
            want = (self.protocol["test_export_sha256"] if split == "test" else
                    self.protocol["development_exports_sha256"][split])
            assert digest == want
        else:
            raw = self.files.load_rows(split, self.plan)
            digest = self.plan["splits"][split]["sha256"]
        rows = list(self.make_rows(raw, self.protocol["output_token_reservations"], self.env.models))
        return raw, rows, digest

    def observations(self, raw, rows, length_model):
        if self.tokens:
            text = self.with_predictions(rows, self.predict(self.text_model, [r.question for r in rows]))
        else:
            text = self.transform("cost", rows, raw, self.text_model, self.env.reference)
        n = len(text[0].probabilities)
        return n, with_length(text, length_model)

    def load_length_archive(self):
        archive = self.length_ref
        config = self.read(archive.FREEZE)
        assert config["protocol_sha256"] == self.protocol_sha
        for key, file in (
            ("predictor_sha256", archive.PREDICTOR),
            ("validation_candidates_sha256", archive.OUT/"validation_candidates.json"),
            ("source_sha256", self.project/"run_length_guided.py"),
        ):
            assert config[key] == self.files.digest(file), key
        return self.joblib.load(archive.PREDICTOR), config

    def baseline(self, split, data_sha):
        directory = self.project/"artifacts"/split
        files = (directory/"summary.json", directory/"evaluation_traces.json")
        for file in files:
            assert self.files.digest(file) == self.package_hashes[file.relative_to(self.project).as_posix()], file
        result, traces = map(self.read, files)
        assert result["dataset_sha256"] == data_sha and result["protocol_sha256"] == self.protocol_sha
        assert result["models"] == list(self.env.models) and result["seeds"] == list(self.seeds)
        assert result["episode_length"] == self.env.episode_length if self.tokens else len(result["models"]) == 3
        return result, traces

    def length_rule(self, obs, features, penalty, weight=0.0):
        agents = [None] * len(self.seeds) if not weight else self.text_agents
        return [guided(self.env, features, "length", penalty, weight, a) for a in agents]

    def simulate(self, rows, policies):
        replay = []
        for seed, policy in zip(self.seeds, policies, strict=True):
            stat, trace = self.env.replay(rows, policy, seed=seed)
            audit_events(rows, self.env, stat, trace)
            replay.append((stat, trace))
        return replay

    def stats(self, replay):
        return {key: mean(item[0][key] for item in replay) for key in self.env.metric_keys}

    def measures(self, rows, baseline, replay_sets):
        if self.tokens:
            from ledger import summarize
            return summarize(replay_sets, self.env, self.protocol, len(rows), baseline["oracle_dp"]["correct"])
        results, traces = {}, {}
        fields = (*self.env.metric_keys, "budget_utilization", "unused_micro", "oracle_gap",
                  "observed_pairs", "coverage", "served_fraction")
        for name, (runs, deterministic) in replay_sets.items():
            seeds = [dict(seed=seed, **self.base.audit_trace(
                m, t, rows, self.env, baseline["oracle_dp"]["correct"]))
                for seed,(m,t) in zip(self.seeds, runs, strict=True)]
            results[name] = dict({field: mean(row[field] for row in seeds) for field in fields},
                                 seeds=seeds, deterministic=deterministic)
            traces[name] = {str(seed): t for seed,(_,t) in zip(self.seeds, runs, strict=True)}
        return results, traces

    def train_3(self, train, val, save_dir):
        import torch
        config = deepcopy(self.read(self.base.POLICIES/"feedback_dqn/config.json"))
        assert torch.cuda.is_available()
        config.update(state_dim=3, state_version=f"{self.group}_three_features_v1", device="cuda",
                      observation=["budget", "remaining_requests", "question_utf8_bytes"], device_name=torch.cuda.get_device_name(0),
                      torch_version=str(torch.__version__))
        path = save_dir/"config.json"
        save(path, config)
        train_gpu = source_gpu_trainer(self.project,self.group,self.output)
        self.env.state_dim = 3
        try:
            selected = train_gpu(self.env, train, val, config, self.files.digest(path), save_dir)
        finally:
            self.env.state_dim = 3 + 2*self.env.skip
        save(save_dir/"selected.json",selected)

    def develop(self, fit_three):
        phase = self.output/"frozen.json"
        assert not phase.exists(), phase
        train_raw, train, train_sha = self.data("train")
        val_raw, val, val_sha = self.data("val")
        assert not {x["id"] for x in train_raw}.intersection(x["id"] for x in val_raw)
        baseline, _ = self.baseline("validation", val_sha)
        if self.tokens:
            length_model, prior = self.load_length_archive()
            reserve = prior["future_token_reserve"]
        else:
            length_model = fit_length(train)
            reserve = min(mean(row.fees[i] for row in train) for i in range(self.env.skip))
        path = self.output/"length_predictor.joblib"
        self.joblib.dump(length_model, path)
        self.env.reserve_per_future_request = reserve
        features, combo = self.observations(val_raw, val, length_model)
        candidates = {}
        if self.tokens:
            len_penalty, len_weight = prior["penalty"], prior["q_weight"]
            candidates["original_six_length_validation"] = self.read(
                self.length_ref.OUT/"validation_candidates.json")
        else:
            candidates[LENGTH] = [
                dict(penalty=p, **self.stats(self.simulate(combo, self.length_rule(combo, features, p))))
                for p in PENALTIES
            ]
            len_penalty = self.best(candidates[LENGTH], "penalty")["penalty"]
            candidates[LENGTH_Q] = [
                dict(weight=w, **self.stats(self.simulate(combo, self.length_rule(combo, features, len_penalty, w))))
                for w in WEIGHTS
            ]
            len_weight = self.best(candidates[LENGTH_Q], "weight")["weight"]
        candidates[TEXT_Q] = [
            dict(weight=w, **self.stats(self.simulate(combo, [
                guided(self.env, features, "text", self.text_penalty, w, a) for a in self.text_agents])))
            for w in WEIGHTS
        ]
        text_weight = self.best(candidates[TEXT_Q], "weight")["weight"]
        save(self.output/"validation_candidates.json",candidates)
        print(f"{self.group}: validation selected length penalty {len_penalty:g}, "
              f"length Q weight {len_weight:g}, text Q weight {text_weight:g}.", flush=True)
        checkpoint_dir = self.output/"three_feature_checkpoints"
        if fit_three:
            self.train_3(train,val,checkpoint_dir)
        weights = {}
        if fit_three:
            for name in ["config.json", "selected.json", *(f"seed{s}.pt" for s in self.seeds)]:
                weights[name] = self.files.digest(checkpoint_dir/name)
        frozen = dict(
            group=self.group, protocol_sha256=self.protocol_sha, train_sha256=train_sha,
            validation_sha256=val_sha, length_predictor_sha256=self.files.digest(path),
            validation_candidates_sha256=self.files.digest(self.output/"validation_candidates.json"),
            test_sha256=(self.protocol["test_export_sha256"] if self.tokens else self.plan["splits"]["test"]["sha256"]),
            script_sha256=self.files.digest(Path(__file__)), future_reserve=reserve,
            length_penalty=len_penalty, length_weight=len_weight, text_penalty=self.text_penalty,
            text_weight=text_weight, three_feature_checkpoints=weights,
        )
        save(phase, frozen)

    def best(self, rows, key):
        return min(rows, key=lambda r: (-r["correct"], r[self.env.spend_key], r[key]))

    def evaluate(self, split):
        frozen = self.read(self.output/"frozen.json")
        for key, file in (
            ("protocol_sha256", self.base.PROTOCOL), ("script_sha256", Path(__file__)),
            ("length_predictor_sha256", self.output/"length_predictor.joblib"),
            ("validation_candidates_sha256", self.output/"validation_candidates.json")
        ):
            assert frozen[key] == self.files.digest(file), key
        data_spec = "test" if split == "test" else "val"
        raw, rows, data_sha = self.data(data_spec)
        assert data_sha == frozen[split+"_sha256"]
        existing, existing_traces = self.baseline(split,data_sha)
        length_model = self.joblib.load(self.output/"length_predictor.joblib")
        features, combo = self.observations(raw, rows, length_model)
        self.env.reserve_per_future_request = frozen["future_reserve"]
        length_penalty, length_weight = frozen["length_penalty"], frozen["length_weight"]
        length = self.simulate(combo, self.length_rule(combo, features, length_penalty))
        length_q = self.simulate(combo, self.length_rule(combo, features, length_penalty, length_weight))
        replays = {
            LENGTH: (length,True), LENGTH_Q: (length_q,False),
            TEXT_Q: (self.simulate(combo,[
                guided(self.env,features,"text",frozen["text_penalty"],frozen["text_weight"],agent)
                for agent in self.text_agents]),False),
            RESERVE_Q: (self.simulate(combo,[
                guided(self.env,features,"reserve_q",agent=agent) for agent in self.text_agents]),False)
        }
        if not self.tokens:
            text_rule = guided(self.env,features,"text",frozen["text_penalty"])
            replays[TEXT] = (self.simulate(combo,[text_rule]*len(self.seeds)),True)
        if frozen["three_feature_checkpoints"]:
            directory = self.output/"three_feature_checkpoints"
            for name, sha in frozen["three_feature_checkpoints"].items():
                assert self.files.digest(directory/name) == sha, name
            agents = self.base.load_agents(directory,self.protocol,"cpu")
            replays[DQN_3] = (self.simulate(rows,[make_basic_policy(a) for a in agents]),False)
        added, traces = self.measures(rows,existing,replays)
        assert not added.keys() & existing["methods"].keys()
        if self.tokens:
            old_dir = self.length_ref.OUT/split
            archive = self.read(old_dir/"summary.json")
            archive_trace = self.read(old_dir/"evaluation_traces.json")
            assert archive["dataset_sha256"] == data_sha and archive["protocol_sha256"] == self.protocol_sha
            for name in (LENGTH, LENGTH_Q):
                assert traces[name] == archive_trace["methods"][name], (split,name)
        elif split == "test":
            previous = self.read(self.archive/"test/summary.json")
            previous_trace = self.read(self.archive/"test/evaluation_traces.json")
            assert previous["dataset_sha256"] == data_sha
            assert all(previous["methods"][k]["correct"] == v["correct"] for k,v in existing["methods"].items())
            assert traces[TEXT] == previous_trace["methods"][TEXT], "Restored CNY text rule differs from archive"
        combined = {**existing["methods"], **added}
        trace_map = {**existing_traces["methods"], **traces}
        path = self.output/split
        meta = dict(dataset_sha256=data_sha, protocol_sha256=self.protocol_sha,
                    freeze_sha256=self.files.digest(self.output/"frozen.json"),
                    scope="Historical API-answer replay, original budget and order, supplemental strategies frozen on validation",
                    expanded_methods=list(added), **{key:frozen[key] for key in
                        ("future_reserve","length_penalty","length_weight","text_penalty","text_weight")})
        if self.tokens:
            from reporting import write_report
            write_report(path,self.protocol,split,rows,combined,trace_map,existing["oracle_dp"],
                         existing_traces["oracle_dp"],**meta)
        else:
            ranking = sorted(combined,key=lambda n:(-combined[n]["correct"],combined[n]["cost_micro"],n))
            self.base.write_results(path,dict(existing, **meta, methods=combined, ranking=ranking),
                                    dict(methods=trace_map,oracle_dp=existing_traces["oracle_dp"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=GROUPS)
    parser.add_argument("--stage",choices=("all","develop","evaluate"),default="all")
    parser.add_argument("--skip-three-feature-training",action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    experiment = Experiment(args.group)
    if args.stage != "evaluate":
        experiment.develop(not args.skip_three_feature_training)
    if args.stage != "develop":
        experiment.evaluate("validation")
        experiment.evaluate("test")


if __name__ == "__main__":
    main()
