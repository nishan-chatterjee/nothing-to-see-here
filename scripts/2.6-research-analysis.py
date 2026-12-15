#!/usr/bin/env python
"""Audit and analyse the completed sensitivity encoders and frozen adaptive policies."""

# 1. Frozen sources and alignment. Detailed arrays stay under outputs/research-analysis.
import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import numpy as np
from sensdoc.data import BASELINE, DATA, LABELS, ROOT, SEEDS, file_sha, fingerprint, read_json, write_json
from sensdoc.scoring import PRIMARY_TRACK, evaluation_artifacts, metric_values, scores, training_artifacts, verified_prediction

OUTPUT = ROOT/'outputs/research-analysis'
OOF = ROOT/'outputs/oof-policy-learning/3-fold-assessment'
ANALYSIS_SEED = 260615
FACTOR_DRAWS = 10000


def stage(stem):
    spec = importlib.util.spec_from_file_location('stage_'+stem.replace('-', '_').replace('.', '_'), ROOT/'scripts'/f'{stem}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def catalogue(root, family):
    found = [(p, read_json(p)) for p in root.glob('encoder-catalogue-*.json')]
    found = [(p, m) for p, m in found if m['experiment_family'] == family and m['suite'] == 'full' and not m['fixture']]
    if len(found) != 1:
        raise ValueError(f'Expected one full production catalogue for {family}')
    path, manifest = found[0]
    training = stage('2.1-training-encoders')
    training.validate_experiment_manifest(manifest)
    control = training.control_directory(root, manifest)
    ledger = read_json(control/'_manifest-status.json')
    if ledger['manifest_sha256'] != fingerprint(manifest):
        raise ValueError('Ledger identity changed')
    return manifest, control, ledger


def config_name(config):
    return '/'.join(config[k] for k in ('model', 'context', 'aggregation'))


def cohort_fields(rows):
    return {key: np.asarray([row[field] for row in rows]) for key, field in (
        ('ids', 'doc_id'), ('truth', 'true_label_id'), ('groups', 'group_id'),
        ('language', 'language'), ('generator', 'generator'), ('lengths', 'reference_bert_tokens'),
        ('tokens', 'original_encoder_tokens'), ('chunk_count', 'chunk_count'),
        ('overlap', 'original_cross_test_group'))}


def assert_metrics(actual, reported):
    a, b = metric_values(actual), metric_values(reported)
    for key in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall',
                'weighted_f1','qwk','ordinal_mae','nll','ece','brier','ucr','sucr','ocr','mean_realized_cost'):
        if not np.isclose(a[key], b[key], rtol=2e-6, atol=2e-7):
            raise ValueError(f'Rescoring differs for {key}: {a[key]} / {b[key]}')


def audit(output):
    training = stage('2.1-training-encoders')
    comparison = stage('2.2-model-comparison')
    from sensdoc.publication import historical_artifact_paths
    fixed, fixed_control, fixed_ledger = catalogue(BASELINE, 'fixed-cumulative')
    oof, oof_control, oof_ledger = catalogue(OOF, 'oof-encoder')
    training.verify_oof_roles(oof['partition_design'], fixture=False)
    historical_artifact_paths(BASELINE)
    inventory, counts, arrays, descriptors = [], Counter(), {}, {}
    for name, root, manifest, control, ledger in (
        ('fixed', BASELINE, fixed, fixed_control, fixed_ledger), ('oof', OOF, oof, oof_control, oof_ledger)):
        if len(manifest['jobs']) != {'fixed':339, 'oof':388}[name]:
            raise ValueError('Experiment membership changed')
        plan = read_json(control/'evaluation-plan.json')
        historical_plan = read_json(BASELINE/'evaluation-plan.json')
        for number, job in enumerate(manifest['jobs'], 1):
            cfg = job['config']
            out = root/job['relative_path']
            states = ledger['runs'][job['run_id']]
            if any(states[phase]['state'] != 'complete' for phase in ('train', 'evaluate')):
                raise ValueError(f'Unfinished operation: {out}')
            effective_plan = plan if 'experiment_family' in cfg else historical_plan
            index = training_artifacts(out, job)
            report = evaluation_artifacts(out, job, index, effective_plan)
            comparison.retained_artifacts(out,job,index,report,training,False)
            train = read_json(out/'train-report.json')
            counts.update(runs=1, validation_epochs=len(train['history']))
            counts['retained_weights'] += len({item['snapshot'] for item in index['criteria'].values()
                                              if (out/item['snapshot']).is_file()})
            roles = report.get('prediction_roles', {'test': report})
            for role, record in roles.items():
                if 'partition' in cfg:
                    ids = manifest['partition_design'][cfg['partition']][role]
                else:
                    ids = read_json(DATA/cfg['dataset_protocol']/'split-manifest.json')['partition_ids']['test']
                cache = {}
                for track, result in record['results'].items():
                    path = out/result['predictions']
                    if path.name not in cache:
                        rows = verified_prediction(path, {'file': path.name, 'sha256': result['predictions_sha256']},
                                                   ids=ids, role=role, key=job['key'], epoch=result['epoch'],
                                                   weights=result['checkpoint_sha256'])
                        by_id = {row['doc_id']:row for row in rows}
                        rows = [by_id[i] for i in sorted(ids)]
                        probability = np.asarray([row['probabilities'] for row in rows])
                        truth = np.asarray([row['true_label_id'] for row in rows])
                        computed = scores(truth, probability)
                        assert_metrics(computed, result['metrics'])
                        cache[path.name] = (rows, probability)
                        counts.update(prediction_files=1, prediction_rows=len(rows))
                    counts['checkpoint_track_evaluations'] += 1
                    rows, probability = cache[path.name]
                    key = f'{name}|{cfg["dataset_protocol"]}|{cfg.get("partition", "fixed")}|{role}'
                    if track == PRIMARY_TRACK:
                        desc = cohort_fields(rows)
                        if key in descriptors:
                            for field in ('ids','truth','groups','language','generator','lengths','overlap'):
                                if not np.array_equal(descriptors[key][field],desc[field]):
                                    raise ValueError('Aligned cohort descriptors differ')
                        else:
                            descriptors[key] = desc
                        config = config_name(cfg)
                        seed = cfg['seed']
                        arrays[f'{key}|{config}|{seed}'] = probability
                        arrays[f'{key}|{config}|{seed}|logits'] = np.asarray([r['logits'] for r in rows])
                        payload = read_json(path)
                        batches = {b['index']: b['seconds']/b['documents'] for b in payload['batches']}
                        arrays[f'{key}|{config}|{seed}|costs'] = np.asarray([batches[r['batch_index']] for r in rows])
                        arrays[f'{key}|{config}|{seed}|tokens'] = desc['tokens']
                        arrays[f'{key}|{config}|{seed}|chunks'] = desc['chunk_count']
                    inventory.append(dict(cohort=name, protocol=cfg['dataset_protocol'], model=cfg['model'],
                        context=cfg['context'], aggregation=cfg['aggregation'], head=cfg['head_type'], loss=cfg['loss'],
                        configuration=config_name(cfg), seed=cfg['seed'], partition=cfg.get('partition','fixed'),
                        role=role, track=track, epoch=result['epoch'], metrics=metric_values(result['metrics']),
                        train_gpu_hours=states['train'].get('allocated_gpu_hours'),
                        evaluate_gpu_hours=states['evaluate'].get('allocated_gpu_hours'),
                        train_seconds=train['duration_seconds'], epochs=len(train['history']),
                        peak_train_gib=train['peak_gpu_allocated_bytes']/2**30,
                        peak_evaluate_gib=report['peak_gpu_allocated_bytes']/2**30,
                        hardware=states['train'].get('gpu',{}).get('gpu','NVIDIA A40'),
                        evaluation_seconds=report['duration_seconds']))
            if number % 16 == 0:
                print(f'Audited {name} {number}/{len(manifest["jobs"])}', flush=True)
    for key, fields in descriptors.items():
        for field, values in fields.items():
            arrays[f'{key}|{field}'] = values
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/'aligned-predictions.npz', **arrays)
    identity = {'fixed':fingerprint(fixed), 'oof':fingerprint(oof), 'analysis':file_sha(Path(__file__))}
    write_json(output/'inventory.json',dict(identity=identity, counts=dict(counts), rows=inventory),compact=True)
    print('Artifact audit and aligned numerical cache complete.', flush=True)


# 2. Aggregate tables. Variability here refers to three independent training seeds.
def checkpoint_check(output):
    import gc
    import torch

    training = stage('2.1-training-encoders')
    training.load_training_dependencies()
    manifest, _, _ = catalogue(OOF, 'oof-encoder')
    policy_path = next((OOF/'policies').glob('*/frozen-policies.json'))
    frozen = read_json(policy_path)
    benchmark = read_json(policy_path.parent/'benchmark.json')
    names = sorted({name for row in benchmark['scenarios'] for name, count in row['actual_calls'].items() if count})
    jobs = {config_name(job['config']):job for job in manifest['jobs'] if job['config']['partition']=='refit'}
    reference = training.load_tokenizer('bert')
    results = []
    for name in names:
        job = jobs[name]
        cfg = job['config']
        out = OOF/job['relative_path']
        selected = read_json(out/'checkpoint-index.json')['criteria'][PRIMARY_TRACK]
        weights_path = out/selected['snapshot']
        if file_sha(weights_path) != selected['weights_sha256']:
            raise ValueError('Benchmark checkpoint checksum differs')
        tokenizer = reference if cfg['model']=='bert' else training.load_tokenizer(cfg['model'])
        model = training.configure_head(training.load_model(cfg['model']),cfg).eval()
        checkpoint = training.load_checkpoint(weights_path,job)
        # Strict restoration includes the classifier and every added document-level parameter.
        model.load_state_dict(checkpoint['state_dict'],strict=True)
        report = read_json(out/'test-report.json')['prediction_roles']['assessment']['results'][PRIMARY_TRACK]
        payload = read_json(out/report['predictions'])
        by_id = {row['doc_id']:row for row in payload['predictions']}
        ids = sorted(by_id)[:4]
        _, records = training.source_partition(cfg,job['identity'],'train')
        source = [records[i] for i in ids]
        dataset = training.EncodedDataset(source,tokenizer,reference,cfg)
        window = max(model.config.attention_window) if cfg['model']=='longformer' else None
        collate = training.Collator(tokenizer,window)
        probabilities = []
        with torch.inference_mode():
            for i in range(len(dataset)):
                inputs, indices, counts, _, _ = collate([dataset[i]])
                aggregation = cfg['aggregation']
                if aggregation in ('mean-logits','smooth-evidence'):
                    raw = model(**inputs).logits.float()
                    logits = (training.mean_logits(raw,indices,counts) if aggregation=='mean-logits'
                              else training.smooth_evidence(raw,indices,counts,cfg['aggregation_parameters']['beta']))
                else:
                    raw, hidden = training.hidden_at_classifier(model,inputs,None)
                    logits, _, _ = training.pool_learned(model,raw,hidden,indices,counts)
                probabilities.append(logits.softmax(-1).numpy()[0])
        actual = np.asarray(probabilities)
        saved = np.asarray([by_id[i]['probabilities'] for i in ids])
        result = dict(configuration=name,documents=len(ids),all_checkpoint_keys_restored=True,
                      max_absolute_probability_difference=float(abs(actual-saved).max()),
                      argmax_agreement=float((actual.argmax(1)==saved.argmax(1)).mean()),
                      comparison='CPU FP32 verification versus saved GPU BF16 evaluation; batch size one')
        results.append(result)
        print('Checkpoint inference',result,flush=True)
        del model, checkpoint, dataset, payload
        gc.collect()
    write_json(output/'checkpoint-agreement.json',dict(benchmark_models=len(names),rows=results))


def seed_summary(rows):
    fields = rows[0]['metrics']
    return {key:dict(mean=float(np.mean([r['metrics'][key] for r in rows])),
                     sample_sd=float(np.std([r['metrics'][key] for r in rows],ddof=1)) if len(rows)>1 else None,
                     n=len(rows)) for key in fields if all(r['metrics'][key] is not None for r in rows)}


def attempts(state):
    return [*state.get('previous_attempts',[]),state]


def allocated_hours(state):
    return sum(row.get('allocated_gpu_hours',0.) for row in attempts(state))


def verify_cohorts(output):
    arrays=np.load(output/'aligned-predictions.npz',allow_pickle=False)
    splits={p:read_json(DATA/p/'split-manifest.json') for p in ('original','clean')}
    manifest,_,_=catalogue(OOF,'oof-encoder')
    checked=0
    for key in arrays.files:
        if not key.endswith('|ids'):
            continue
        prefix=key[:-4]
        cohort,protocol,partition,role=prefix.split('|')
        ids=arrays[key]
        expected=(manifest['partition_design'][partition][role] if cohort=='oof' else
                  splits[protocol]['partition_ids'][role])
        if ids.tolist()!=sorted(expected):
            raise ValueError('Canonical cohort membership or order differs')
        metadata=[splits[protocol]['documents'][key] for key in ids]
        for field,values in (
            ('truth',[LABELS.index(row['label']) for row in metadata]),
            ('groups',[row['group_id'] for row in metadata]),
            ('language',[row['language'] for row in metadata]),
            ('generator',[row['model'] for row in metadata]),
            ('overlap',[row['original_cross_test_group'] for row in metadata])):
            if not np.array_equal(arrays[prefix+'|'+field],values):
                raise ValueError('Prediction cohort differs from frozen source metadata: '+field)
        checked+=1
    print(f'Verified canonical labels, family membership, source metadata and order for {checked} cohorts.',flush=True)


def tables(output):
    verify_cohorts(output)
    data = read_json(output/'inventory.json')
    historical_manifest=read_json(BASELINE/'experiment-manifest.json')
    historical_ledger=read_json(BASELINE/'_manifest-status.json')['runs']
    historical_states={(config_name(job['config']),job['config']['seed'],job['config']['dataset_protocol']):
                       historical_ledger[job['run_id']] for job in historical_manifest['jobs']}
    grouped = defaultdict(list)
    fixed_manifest,_,fixed_ledger=catalogue(BASELINE,'fixed-cumulative')
    fixed_states={(config_name(job['config']),job['config']['seed'],job['config']['dataset_protocol']):
                  fixed_ledger['runs'][job['run_id']] for job in fixed_manifest['jobs']}
    validation=defaultdict(list)
    for job in fixed_manifest['jobs']:
        cfg=job['config']
        if cfg['dataset_protocol']!='clean':
            continue
        out=BASELINE/job['relative_path']
        history=read_json(out/'train-report.json')['history']
        index=read_json(out/'checkpoint-index.json')
        for track,item in index['criteria'].items():
            validation[config_name(cfg),track].append(metric_values(history[item['epoch']-1]['validation']))
    for row in data['rows']:
        identity=(row['configuration'],row['seed'],row['protocol'])
        if row['cohort']=='fixed':
            state=historical_states.get(identity,fixed_states[identity])
            row['train_gpu_hours']=allocated_hours(state['train'])
            row['evaluate_gpu_hours']=allocated_hours(state['evaluate'])
            hardware={a['gpu']['gpu'] for a in attempts(state['train']) if a.get('gpu')}
            row['hardware']=', '.join(sorted(hardware)) or row['hardware']
        if row['cohort']=='fixed' and row['protocol']=='clean':
            grouped[row['configuration'],row['track']].append(row)
    rows = []
    for (name,track),members in sorted(grouped.items()):
        if len(members)!=3 or {r['seed'] for r in members}!=set(SEEDS):
            raise ValueError('Expected all three fixed seeds')
        rows.append(dict(configuration=name,track=track,model=members[0]['model'],context=members[0]['context'],
                         aggregation=members[0]['aggregation'],head=members[0]['head'],loss=members[0]['loss'],
                         metrics=seed_summary(members),validation=seed_summary([{'metrics':r} for r in validation[name,track]]),
                         training_gpu_hours=sum(r['train_gpu_hours'] or 0 for r in members),
                         mean_train_seconds=float(np.mean([r['train_seconds'] for r in members])),
                         mean_epochs=float(np.mean([r['epochs'] for r in members])),
                         mean_peak_train_gib=float(np.mean([r['peak_train_gib'] for r in members])),
                         hardware=members[0]['hardware']))
    write_json(output/'fixed-summary.json',dict(configurations=len(grouped)//3,source_identity=data['identity'],rows=rows),compact=True)
    resources=[]
    for cohort,root,family in (('fixed',BASELINE,'fixed-cumulative'),('oof',OOF,'oof-encoder')):
        manifest,_,ledger=catalogue(root,family)
        by_hardware=defaultdict(Counter)
        for job in manifest['jobs']:
            cfg=job['config']
            identity=(config_name(cfg),cfg['seed'],cfg['dataset_protocol'])
            state=historical_states[identity] if cohort=='fixed' and identity in historical_states else ledger['runs'][job['run_id']]
            for phase in ('train','evaluate'):
                for attempt in attempts(state[phase]):
                    hardware=(attempt.get('gpu') or {}).get('gpu','unrecorded hardware')
                    by_hardware[hardware][phase]+=attempt.get('allocated_gpu_hours',0.)
        resources.extend(dict(cohort=cohort,hardware=hardware,recorded_gpu_hours=dict(hours))
                         for hardware,hours in by_hardware.items() if sum(hours.values()))
    write_json(output/'resources.json',dict(rows=resources,
        interpretation='Recorded worker allocation hours include retained previous attempts. Unrecorded interrupted time and idle reservation are excluded.'))
    print(f'Wrote {len(rows)} fixed checkpoint/configuration summaries.',flush=True)


# 3. Predefined factor contrasts. These are follow-up analyses of an explored test set.
def chunk_diagnostics(manifest):
    from scipy.special import logsumexp,softmax
    result=[]
    eligible=[j for j in manifest['jobs'] if j['config']['dataset_protocol']=='clean' and
              j['config']['context'].endswith('chunks') and j['config']['aggregation']!='hierarchical-attention']
    for number,job in enumerate(eligible,1):
        cfg=job['config'];out=BASELINE/job['relative_path']
        selected=read_json(out/'test-report.json')['results'][PRIMARY_TRACK]
        rows=read_json(out/selected['predictions'])['predictions']
        values=[];reconstruction=0.
        for row in rows:
            chunks=row['chunk_predictions'];z=np.asarray([c['logits'] for c in chunks]);kind=cfg['aggregation']
            p=softmax(z,axis=1);k=len(chunks)
            if kind=='attention':
                gate=np.asarray([c['attention_weight'] for c in chunks])
            if kind.startswith('ordinal-'):
                cumulative=np.asarray([c['ordinal_cumulative_probabilities'] for c in chunks])
            def pool(indices):
                if kind=='mean-logits':return softmax(z[indices].mean(0))
                if kind=='smooth-evidence':
                    beta=cfg['aggregation_parameters']['beta'];logp=z[indices]-logsumexp(z[indices],axis=1,keepdims=True)
                    return softmax((logsumexp(beta*logp,axis=0)-np.log(len(indices)))/beta)
                if kind=='attention':
                    return softmax(np.average(z[indices],axis=0,weights=gate[indices])) if gate[indices].sum()>0 else None
                q=cumulative[indices].mean(0) if kind=='ordinal-mean' else cumulative[indices].max(0)
                probabilities=np.maximum(-np.diff(q,prepend=1.,append=0.),cfg['aggregation_parameters']['probability_floor'])
                return probabilities/probabilities.sum()
            indices=np.arange(k);base=pool(indices);saved=np.asarray(row['probabilities'])
            reconstruction=max(reconstruction,float(abs(base-saved).max()))
            if k<=1:continue
            votes=np.bincount(p.argmax(1),minlength=4)/k
            strong=int(p[:,-1].argmax());truth=row['true_label_id'];action=int(saved.argmax())
            removed=pool(np.delete(indices,strong))
            values.append(dict(vote_disagreement=1-float(votes.max()),
                max_restricted_minus_document=float(p[:,-1].max()-saved[-1]),
                high_chunk_document_low=float(p.argmax(1).max()>=2 and action<2),
                underclassified_despite_chunk=float(action<truth and p.argmax(1).max()>=truth),
                removal_delta=float(removed[-1]-base[-1]) if removed is not None else None,
                duplication_delta=float(pool(np.append(indices,strong))[-1]-base[-1])))
        if reconstruction>2e-5:raise ValueError('Saved chunk reconstruction differs for '+config_name(cfg))
        result.append(dict(configuration=config_name(cfg),seed=cfg['seed'],eligible_documents=len(values),
            reconstruction_max_difference=reconstruction,
            undefined_attention_removals=sum(v['removal_delta'] is None for v in values),
            **{metric:float(np.mean([v[metric] for v in values if v[metric] is not None]))
               if any(v[metric] is not None for v in values) else None for metric in values[0]}))
        if number%15==0:print(f'Chunk diagnostics {number}/{len(eligible)}',flush=True)
    return result


def dataset_analysis(output):
    import re
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sensdoc.data import records
    from sensdoc.scoring import WORD_FAMILIES

    arrays=np.load(output/'aligned-predictions.npz',allow_pickle=False)
    prefix='fixed|clean|fixed|test'
    ids=arrays[prefix+'|ids']
    truth=arrays[prefix+'|truth']
    families=arrays[prefix+'|groups']
    split=read_json(DATA/'clean/split-manifest.json')
    corpus={row['doc_id']:row for part in ('train','test') for row in records('clean',part)}
    source=[corpus[key] for key in ids]
    manifest,_,_=catalogue(BASELINE,'fixed-cumulative')
    anchor=next(j for j in manifest['jobs'] if j['config']['dataset_protocol']=='clean' and
                j['config']['model']=='bert' and j['config']['context']=='truncated' and j['config']['seed']==SEEDS[0])
    out=BASELINE/anchor['relative_path']
    result=read_json(out/'test-report.json')['results'][PRIMARY_TRACK]
    payload=read_json(out/result['predictions'])
    cut={r['doc_id']:r['processed_character_span'][1] for r in payload['predictions']}
    regexes={name:re.compile(pattern,re.I) for name,pattern in WORD_FAMILIES.items()}
    features={
        'Language':arrays[prefix+'|language'], 'Class':np.asarray([LABELS[i] for i in truth]),
        'Generator':arrays[prefix+'|generator'],
        'Guidelines':np.asarray(['yes' if r['guideline'] else 'no' for r in source]),
        'BERT reference tokens':np.select([arrays[prefix+'|lengths']<=512,arrays[prefix+'|lengths']<=1024],
                                          ['≤512','513–1,024'],default='>1,024'),
        'Accepted cross-split family':np.where(arrays[prefix+'|overlap'],'yes','no'),
    }
    own_before=np.asarray([bool(regexes[r['label']].search(r['text'][:cut[r['doc_id']]])) for r in source])
    own_after=np.asarray([bool(regexes[r['label']].search(r['text'][cut[r['doc_id']]:])) for r in source])
    features['Supplied-class terminology position']=np.select(
        [own_before,own_after],['within visible BERT span','only beyond visible BERT span'],default='absent')
    features['Standalone class marking']=np.asarray(['yes' if any(
        expression.fullmatch(line.strip(' \t#*:-–—[]()')) for expression in regexes.values()
        for line in row['text'].splitlines()) else 'no'
        for row in source])
    fixed_rows=[r for r in read_json(output/'fixed-summary.json')['rows'] if r['track']==PRIMARY_TRACK]
    focus=['bert/truncated/mean-logits','mmbert/truncated/mean-logits','mmbert/full-context/mean-logits',
           'longformer/full-context/mean-logits']
    for metric,sign in (('macro_f1',-1),('mean_realized_cost',1),('nll',1)):
        name=min(fixed_rows,key=lambda r:sign*r['validation'][metric]['mean'])['configuration']
        if name not in focus:
            focus.append(name)
    subgroups=[]
    class_metrics=[]
    for name in sorted(r['configuration'] for r in fixed_rows):
        ps=[arrays[f'{prefix}|{name}|{seed}'] for seed in SEEDS]
        complete=[scores(truth,p)['per_class'] for p in ps]
        for label in LABELS:
            class_metrics.append(dict(configuration=name,label=label,
                metrics=seed_summary([{'metrics':run[label]} for run in complete])))
        chunks=arrays[f'{prefix}|{name}|{SEEDS[0]}|chunks']
        tokens=arrays[f'{prefix}|{name}|{SEEDS[0]}|tokens']
        dimensions={**features,
            'Actual encoder tokens':np.select([tokens<=512,tokens<=1024],['≤512','513–1,024'],default='>1,024'),
            'Chunk count':np.select([chunks==1,chunks<=4],['1','2–4'],default='5+')}
        for dimension,values in dimensions.items():
            for value in np.unique(values):
                take=values==value
                measures=[metric_values(scores(truth[take],p[take])) for p in ps]
                metrics=seed_summary([{'metrics':r} for r in measures])
                subgroups.append(dict(configuration=name,dimension=dimension,group=str(value),documents=int(take.sum()),
                                      families=len(np.unique(families[take])),metrics=metrics))
    composition=[]
    for value in np.unique(features['BERT reference tokens']):
        take=features['BERT reference tokens']==value
        for dimension in ('Language','Class','Generator','Guidelines','Supplied-class terminology position'):
            counts=Counter(features[dimension][take])
            composition.extend(dict(length_group=str(value),dimension=dimension,group=str(key),documents=n,
                                    share=n/int(take.sum())) for key,n in counts.items())
    # A small follow-up lexical baseline uses only the fixed fitting pool.
    train=[corpus[key] for key in split['partition_ids']['train']]
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=20000,sublinear_tf=True)
    x=vectorizer.fit_transform([row['text'] for row in train])
    classifier=LogisticRegression(C=1.,max_iter=500)
    classifier.fit(x,[LABELS.index(row['label']) for row in train])
    p=classifier.predict_proba(vectorizer.transform([row['text'] for row in source]))
    lexical=metric_values(scores(truth,p))
    # Generator predictability is an auxiliary shortcut diagnostic, not sensitivity evaluation.
    generators=sorted({row['model'] for row in train})
    generator_model=LogisticRegression(C=1.,max_iter=500)
    generator_model.fit(x,[generators.index(row['model']) for row in train])
    generator_truth=np.asarray([generators.index(row['model']) for row in source])
    generator_probability=generator_model.predict_proba(vectorizer.transform([row['text'] for row in source]))
    generator_metrics=metric_values(scores(generator_truth,generator_probability))
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    def format_features(rows):
        return np.asarray([[np.log1p(len(row['text'])),np.log1p(len(row['text'].split())),
            np.log1p(len(row['text'].splitlines())),
            sum(c.isupper() for c in row['text'])/max(1,sum(c.isalpha() for c in row['text'])),
            *[np.log1p(len(expression.findall(row['text']))) for expression in regexes.values()]] for row in rows])
    formatting=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500))
    formatting.fit(format_features(train),[LABELS.index(row['label']) for row in train])
    formatting_probability=formatting.predict_proba(format_features(source))
    formatting_metrics=metric_values(scores(truth,formatting_probability))
    comparison=stage('2.2-model-comparison')
    reference=max(fixed_rows,key=lambda row:row['validation']['macro_f1']['mean'])['configuration']
    groups,inverse=np.unique(families,return_inverse=True)
    rng=np.random.default_rng(ANALYSIS_SEED)
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000).astype(float)
    swaps=rng.integers(2,size=weights.shape,dtype=np.int8).astype(float)
    reference_counts=comparison.grouped_counts(truth,inverse,len(groups),
        [arrays[f'{prefix}|{reference}|{seed}'].argmax(1) for seed in SEEDS])
    shortcuts={}
    for label,probability in (('lexical',p),('formatting',formatting_probability)):
        baseline=comparison.grouped_counts(truth,inverse,len(groups),[probability.argmax(1)]*len(SEEDS))
        shortcuts[label]=comparison.compare_counts(baseline,reference_counts,weights,swaps)
    for outcomes in (comparison.CORE,comparison.SUPPORTING):
        comparison.holm([row[metric] for row in shortcuts.values() for metric in outcomes])
    # Exploratory conditional association with the full-minus-truncated mmBERT contrast.
    after=np.mean([arrays[f'{prefix}|mmbert/full-context/mean-logits|{seed}'].argmax(1)==truth for seed in SEEDS],axis=0)
    before=np.mean([arrays[f'{prefix}|mmbert/truncated/mean-logits|{seed}'].argmax(1)==truth for seed in SEEDS],axis=0)
    x=[np.ones(len(ids)),np.log1p(arrays[prefix+'|lengths']),own_before.astype(float),own_after.astype(float)]
    labels=['Intercept','Log reference length','Own-class term within BERT span','Own-class term beyond BERT span']
    for dimension in ('Language','Class','Generator','Guidelines'):
        for value in sorted(np.unique(features[dimension]))[1:]:
            x.append((features[dimension]==value).astype(float))
            labels.append(dimension+' / '+str(value))
    x=np.asarray(x).T
    independent=[]
    for column in range(x.shape[1]):
        if np.linalg.matrix_rank(x[:,[*independent,column]])>len(independent):
            independent.append(column)
    omitted=[label for i,label in enumerate(labels) if i not in independent]
    x=x[:,independent]
    labels=[labels[i] for i in independent]
    target=after-before
    estimate=np.linalg.lstsq(x,target,rcond=None)[0]
    groups,inverse=np.unique(families,return_inverse=True)
    rng=np.random.default_rng(ANALYSIS_SEED)
    distribution=[]
    for _ in range(1000):
        mass=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)))[inverse]
        root=np.sqrt(mass)
        distribution.append(np.linalg.lstsq(x*root[:,None],target*root,rcond=None)[0])
    ci=np.percentile(distribution,[2.5,97.5],axis=0)
    associations=[dict(feature=label,coefficient=float(point),ci95=[float(low),float(high)])
                  for label,point,low,high in zip(labels,estimate,*ci)]
    chunk_results=chunk_diagnostics(manifest)
    write_json(output/'dataset-analysis.json',dict(documents=len(ids),focus=focus,subgroups=subgroups,class_metrics=class_metrics,
        composition=composition,lexical_baseline=dict(method='Follow-up fixed C=1 TF-IDF unigram/bigram logistic regression',
            fitting_documents=len(train),test_metrics=lexical,interpretation='Exploratory after prior test inspection'),
        generator_predictability=dict(labels=generators,accuracy=generator_metrics['accuracy'],macro_f1=generator_metrics['macro_f1'],
            interpretation='Auxiliary source-generator classification with the same fitting-only TF-IDF features'),
        formatting_baseline=dict(method='Fixed C=1 logistic regression on length, lines, capitals and four terminology counts',
            fitting_documents=len(train),test_metrics=formatting_metrics),
        shortcut_comparisons=dict(reference=reference,baseline_minus_encoder=shortcuts,draws=5000,
            interpretation='Follow-up paired family comparison; one deterministic CPU fit versus three encoder seeds'),
        conditional_associations=associations,bootstrap_draws=1000,
        conditional_design=dict(rank=len(independent),omitted_collinear_features=omitted,
            condition_number=float(np.linalg.cond(x))),
        chunk_diagnostics=chunk_results,
        interpretation='Associations and model-selected vocabulary are hypotheses. Evidence position uses literal supplied-class terms.'),compact=True)
    print('Dataset subgroup, shortcut baseline and conditional competence analyses complete.',flush=True)


def policy_data(arrays, manifest, role, names):
    parts = ('fold-0','fold-1','fold-2') if role=='oof' else ('refit',)
    vectors = defaultdict(list)
    logits, costs = {}, {}
    jobs = {(config_name(job['config']),job['config']['partition']):job for job in manifest['jobs']}
    for part in parts:
        prefix=f'oof|clean|{part}|{role}'
        ids=manifest['partition_design'][part][role]
        lookup={key:i for i,key in enumerate(arrays[prefix+'|ids'])}
        indices=np.asarray([lookup[i] for i in ids])
        for field in ('ids','truth','groups','lengths','language'):
            vectors[field].extend(arrays[prefix+'|'+field][indices])
        vectors['fold'].extend([part]*len(ids))
        for name in names:
            job=jobs[name,part]
            prefix_config=f'{prefix}|{name}|{job["config"]["seed"]}'
            logits.setdefault(name,[]).append(arrays[prefix_config+'|logits'][indices])
            costs.setdefault(name,[]).append(arrays[prefix_config+'|costs'][indices])
    return {**{field:np.asarray(values) for field,values in vectors.items()},
            'logits':{name:np.concatenate(values) for name,values in logits.items()},
            'costs':{name:np.concatenate(values) for name,values in costs.items()}}


def paired_probability_difference(truth,groups,after,before):
    families,inverse=np.unique(groups,return_inverse=True)
    mass=np.bincount(inverse)
    rng=np.random.default_rng(ANALYSIS_SEED)
    weights=rng.multinomial(len(families),np.full(len(families),1/len(families)),size=5000)
    signs=2*rng.integers(2,size=weights.shape,dtype=np.int8)-1
    correct=np.eye(4)[truth]
    tiny=np.finfo(float).tiny
    differences={
        'nll':-np.log(after[np.arange(len(truth)),truth].clip(tiny,1))+np.log(before[np.arange(len(truth)),truth].clip(tiny,1)),
        'brier':((after-correct)**2).sum(1)-((before-correct)**2).sum(1)}
    results={}
    for metric,delta in differences.items():
        sums=np.bincount(inverse,weights=delta)
        distribution=(weights@sums)/(weights@mass)
        null=(signs@sums)/len(truth)
        effect=float(delta.mean())
        results[metric]=dict(effect=effect,ci95=np.percentile(distribution,[2.5,97.5]).tolist(),
            p_raw=float((1+(abs(null)>=abs(effect)-1e-14).sum())/(1+len(null))))
    stage('2.2-model-comparison').holm(list(results.values()))
    return results


# 4. Replay the original frozen policies and compare development with held-out transfer.
def policies(output):
    policy=stage('2.4-oof-policy-learning')
    manifest,control,_=catalogue(OOF,'oof-encoder')
    plan=read_json(control/'evaluation-plan.json')
    candidates=[]
    for path in (OOF/'policies').glob('*/frozen-policies.json'):
        frozen=read_json(path)
        if frozen['identity']['source']==fingerprint(manifest):
            candidates.append((path,frozen))
    if len(candidates)!=1:
        raise ValueError('Expected one exact frozen production policy cohort')
    source,frozen=candidates[0]
    expected=dict(source=fingerprint(manifest),checkpoint_plan=fingerprint(plan),
                  implementation_sha256=file_sha(ROOT/'scripts/2.4-oof-policy-learning.py'),
                  design_sha256=manifest['partition_source_sha256'])
    if frozen['identity']!=expected or not frozen['frozen'] or frozen['test_accessed']:
        raise ValueError('Frozen policy provenance differs')
    if frozen['label_order']!=list(LABELS) or frozen['reference_cost']!=policy.COST.tolist():
        raise ValueError('Frozen label order or decision utility differs')
    search=read_json(source.parent/'development-search.json')
    saved=read_json(source.parent/'results-summary.json')
    benchmark=read_json(source.parent/'benchmark.json')
    if saved['policy_freeze_sha256']!=file_sha(source) or benchmark['policy_freeze_sha256']!=file_sha(source):
        raise ValueError('Held-out outputs refer to a different policy freeze')
    for name,digest in saved['traces'].items():
        if file_sha(source.parent/name)!=digest:
            raise ValueError('Stored model-call trace changed')
    original={r['id']:r for r in search['candidates']}
    if len(original)!=2614 or len(frozen['policies'])!=58:
        raise ValueError('Policy search membership changed')
    for key,row in frozen['policies'].items():
        if fingerprint(row['policy'])!=key or any(row[field]!=original[key][field] for field in ('policy','development')):
            raise ValueError('Frozen policy differs from its searched specification')
    temperatures={name:value for row in frozen['policies'].values() for name,value in row['parameters']['temperature'].items()}
    calibration_summary=dict(models=len(temperatures),minimum_temperature=min(temperatures.values()),
        maximum_temperature=max(temperatures.values()),temperatures_above_one=sum(t>1 for t in temperatures.values()))
    arrays=np.load(output/'aligned-predictions.npz',allow_pickle=False)
    names=sorted({name for row in frozen['policies'].values() for name in row['policy']['models']})
    rows=[]
    signatures={}
    utility=[]
    heldout_actions={}
    additional_intervals={}
    transfer={}
    rescue_harm=[]
    oracle_bounds={}
    regret={}
    probability_contrasts={}
    for role in ('assessment','test-transfer'):
        data=policy_data(arrays,manifest,role,names)
        traces=read_json(source.parent/f'{role}-routes.json')
        posteriors={}
        role_signatures=defaultdict(list)
        heldout_actions[role]={}
        for key,row in frozen['policies'].items():
            run=policy.run_partition(row['policy'],row['parameters'],data,np.arange(len(data['ids'])))
            metrics=policy.fit_metrics(data,run)
            expected_metrics=saved['results'][role]['policy_metrics'][key]
            for metric in ('macro_f1','qwk','nll','ucr','sucr','ocr','mean_realized_cost','call_fraction','mean_batch_share_seconds'):
                if not np.isclose(metrics[metric],expected_metrics[metric],atol=2e-7,rtol=2e-6):
                    raise ValueError(f'Policy replay differs: {role}/{key}/{metric}')
            actual={name:data['ids'][mask].tolist() for name,mask in run['calls'].items()}
            if actual!=traces[key] or sum(map(len,actual.values()))!=int(run['call_count'].sum()):
                raise ValueError('Model-call trace or billing differs')
            heldout_actions[role][key]=run['actions']
            posteriors[key]=run['probability']
            role_signatures[fingerprint([run['actions'].tolist(),actual])].append(key)
            aliases=[alias for alias,value in {**frozen['selections'],**frozen['reference_controls']}.items() if value==key]
            rows.append(dict(role=role,key=key,aliases=aliases,policy=row['policy'],development=row['development'],
                metrics=metrics,actual_model_calls={name:int(mask.sum()) for name,mask in run['calls'].items()},
                thresholds=row['parameters'].get('threshold'),
                probability_diagnostics=dict(mean_confidence=float(run['probability'].max(1).mean()),
                    argmax_accuracy=float((run['probability'].argmax(1)==data['truth']).mean())),
                decision_sensitivity={rule:metric_values(scores(data['truth'],run['probability'],
                    decisions=policy.decision(run['probability'],rule))) for rule in ('argmax','risk')},
                intervals=saved['results'][role]['conditional_family_intervals'][key]))
            if row['policy']['family']=='utility':
                p=policy.softmax(data['logits'][row['policy']['models'][0]]/row['parameters']['temperature'][row['policy']['models'][0]],axis=1)
                features=policy.soft_features(p,data['lengths'])
                initial=policy.decision(p,row['policy']['decision'])
                matrix=np.asarray(policy.COST)
                for name in row['policy']['models'][1:]:
                    take=run['calls'].get(name,np.zeros(len(initial),bool))
                    if not take.any():
                        continue
                    second=policy.softmax(data['logits'][name]/row['parameters']['temperature'][name],axis=1)
                    alternate=policy.decision((p+second)/2,row['policy']['decision'])
                    realised=matrix[data['truth'],initial]-matrix[data['truth'],alternate]
                    estimate=policy.linear(row['parameters']['utility'][name],features)
                    from scipy.stats import spearmanr
                    corr=spearmanr(estimate[take],realised[take]).statistic
                    utility.append(dict(role=role,key=key,additional_model=name,selected=int(take.sum()),
                        predicted_gain=float(estimate[take].mean()),realised_gain=float(realised[take].mean()),
                        gain_spearman=float(corr) if np.isfinite(corr) else None,
                        benefit_fraction=float((realised[take]>0).mean()),harm_fraction=float((realised[take]<0).mean())))
        signatures[role]=list(role_signatures.values())
        probability_contrasts[role]=paired_probability_difference(data['truth'],data['groups'],
            posteriors[frozen['selections']['nll']],posteriors[frozen['selections']['macro-f1']])
        focus={frozen['selections'][alias] for alias in ('macro-f1','cost','individual/macro-f1',
               'individual/cost','gate/cost','context/cost','utility/cost','compute')}
        focus.add(frozen['reference_controls']['historical-order/2/confidence-batch-30pct'])
        focus.add(frozen['reference_controls']['historical-order/3/uniform/argmax/cal'])
        focus.add(frozen['reference_controls']['historical-order/3/vote/argmax/raw'])
        focus.add(frozen['reference_controls']['historical-order/5/uniform/risk/cal'])
        focus.add(frozen['selections']['nll'])
        additional_intervals[role]={}
        for reference in ('individual/macro-f1','compute','macro-f1','nll','gate/cost'):
            reference_key=frozen['selections'][reference]
            compared={frozen['selections']['utility/cost']} if reference=='gate/cost' else focus
            choices={key:heldout_actions[role][key] for key in compared if key!=reference_key}
            additional_intervals[role][reference]=policy.paired_uncertainty(
                data['truth'],data['groups'],heldout_actions[role][reference_key],choices)
            baseline=heldout_actions[role][reference_key]
            truth=data['truth']
            for key,action in choices.items():
                rescue_harm.append(dict(role=role,reference=reference,key=key,
                    rescues=int(((baseline!=truth)&(action==truth)).sum()),
                    harms=int(((baseline==truth)&(action!=truth)).sum()),
                    cost_benefits=int((policy.COST[truth,action]<policy.COST[truth,baseline]).sum()),
                    cost_harms=int((policy.COST[truth,action]>policy.COST[truth,baseline]).sum())))
        # Hindsight diagnostics only: these choices use labels and cannot be deployed.
        truth=data['truth']
        alternatives=np.stack([z.argmax(1) for z in data['logits'].values()])
        costs=policy.COST[truth[None,:],alternatives]
        best=alternatives[costs.argmin(0),np.arange(len(truth))]
        oracle_bounds[role]=dict(models=len(names),
            accuracy=float((best==truth).mean()),mean_realized_cost=float(costs.min(0).mean()),
            interpretation='Hindsight choice among raw individual decisions in the frozen policy model union; no call-saving claim')
        regret[role]={}
        for objective,metric,direction in (('macro-f1','macro_f1',-1),('qwk','qwk',-1),
                                            ('cost','mean_realized_cost',1),('nll','nll',1)):
            selected=frozen['selections'][objective]
            values=saved['results'][role]['policy_metrics']
            best=min(values,key=lambda key:direction*values[key][metric])
            regret[role][objective]=dict(selected=selected,hindsight_best=best,
                selected_value=values[selected][metric],hindsight_value=values[best][metric],
                regret=direction*(values[selected][metric]-values[best][metric]),
                scope='Original 58 frozen policies only, exploratory hindsight comparison')
        from scipy.stats import spearmanr
        transfer[role]={}
        for development_metric,heldout_metric in (('macro-f1','macro_f1'),('cost','mean_realized_cost'),
                                                 ('nll','nll'),('sucr','sucr'),('seconds','mean_batch_share_seconds')):
            keys=list(frozen['policies'])
            rho=spearmanr([frozen['policies'][key]['development'][development_metric] for key in keys],
                          [saved['results'][role]['policy_metrics'][key][heldout_metric] for key in keys]).statistic
            transfer[role][development_metric]=float(rho)
        print('Replayed',role,len(frozen['policies']),'frozen policies and exact call traces.',flush=True)
    # Additional objective choices use the stored development metrics only.
    exploratory={}
    reference=original[frozen['reference_controls']['historical-primary-argmax']]['development']
    for weights in ((1,1,1),(2,3,1),(1,5,2)):
        for seconds in (.005,.015,.04):
            eligible=[r for r in search['candidates'] if r['development']['seconds']<=seconds and
                      r['development']['macro-f1']>=reference['macro-f1']-.005 and
                      r['development']['ocr']<=reference['ocr']+.01]
            name=f'weights-{weights}-budget-{seconds}'
            selected=min(eligible,key=lambda r:sum(w*r['development'][m] for w,m in zip(weights,('ucr','sucr','ocr')))) if eligible else None
            exploratory[name]=dict(weights=list(weights),seconds=seconds,eligible=len(eligible),
                                   selected=selected['id'] if selected else None,
                                   development=selected['development'] if selected else None)
    families=Counter(r['policy']['family'] for r in search['candidates'])
    chronology={p.name:p.stat().st_mtime for p in source.parent.glob('*.json')}
    if not chronology['frozen-policies.json'] < chronology['assessment-routes.json'] <= chronology['results-summary.json'] < chronology['benchmark.json']:
        raise ValueError('Filesystem chronology does not support freeze before evaluation')
    write_json(output/'policy-analysis.json',dict(identity=expected,search_count=len(original),frozen_count=len(frozen['policies']),
        search_families=dict(families),rows=rows,equivalent_action_and_call_groups=signatures,
        selections=frozen['selections'],reference_controls=frozen['reference_controls'],benchmark=benchmark,
        utility=utility,chronology=chronology,rank_transfer=transfer,
        rescue_harm=rescue_harm,oracle_bounds=oracle_bounds,selection_regret=regret,
        probability_fusion_contrasts=probability_contrasts,
        calibration_summary=calibration_summary,
        followup_selected_policy_intervals=additional_intervals),compact=True)
    write_json(output/'exploratory-development-objectives-v1.json',dict(
        version=1,source_freeze_sha256=file_sha(source),selections=exploratory,
        interpretation='Development-only follow-up after the original held-out study. '
                       'These additional selections require independent confirmation and do not replace the original freeze.'))


def matched(output):
    comparison = stage('2.2-model-comparison')
    table = read_json(output/'fixed-summary.json')['rows']
    names = {row['configuration'] for row in table if row['track']==PRIMARY_TRACK}
    arrays = np.load(output/'aligned-predictions.npz',allow_pickle=False)
    prefix = 'fixed|clean|fixed|test'
    truth, families = arrays[prefix+'|truth'], arrays[prefix+'|groups']
    groups, inverse = np.unique(families,return_inverse=True)
    rng = np.random.default_rng(ANALYSIS_SEED)
    weights = rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=FACTOR_DRAWS).astype(float)
    swaps = rng.integers(2,size=weights.shape,dtype=np.int8).astype(float)
    counts = {name:comparison.grouped_counts(truth,inverse,len(groups),
              [arrays[f'{prefix}|{name}|{seed}'].argmax(1) for seed in SEEDS]) for name in names}
    pairs = defaultdict(list)
    for name in sorted(names):
        model, context, aggregation = name.split('/')
        mean = '/'.join((model,context,'mean-logits'))
        if aggregation in ('smooth-evidence','attention','hierarchical-attention'):
            pairs['categorical-aggregation'].append((name,mean))
        if aggregation.startswith('ordinal-'):
            pairs['ordinal-head-and-loss'].append((name,mean))
        if aggregation=='ordinal-max':
            pairs['ordinal-pooling'].append((name,'/'.join((model,context,'ordinal-mean'))))
        if aggregation=='mean-logits' and context!='truncated':
            pairs['context-versus-truncation'].append((name,'/'.join((model,'truncated','mean-logits'))))
        order=('doc-structure-chunks','semantic-chunks','llm-chunks')
        if context in order:
            for other in order[:order.index(context)]:
                candidate='/'.join((model,other,aggregation))
                if candidate in names:
                    pairs['segmentation'].append((name,candidate))
    short=[r for r in table if r['track']==PRIMARY_TRACK and r['model'] in ('bert','xlmr','mdeberta')]
    nominated={min(short,key=lambda r:sign*r['validation'][metric]['mean'])['configuration']
               for metric,sign in (('macro_f1',-1),('mean_realized_cost',1),('nll',1))}
    pairs['validation-selected-short-versus-native']=[(name,reference) for name in sorted(nominated)
        for reference in ('mmbert/full-context/mean-logits','longformer/full-context/mean-logits')]
    result = {}
    for family, members in pairs.items():
        result[family] = []
        for after,before in members:
            metrics = comparison.compare_counts(counts[after],counts[before],weights,swaps)
            a = comparison.confusion_metrics(counts[after].sum(0))
            b = comparison.confusion_metrics(counts[before].sum(0))
            for metric,record in metrics.items():
                centre = float(b[metric].mean())
                record['before'] = centre
                record['after'] = float(a[metric].mean())
                record['relative_change'] = record['delta']/centre if centre else None
                if metric in comparison.MARGINS:
                    margin=comparison.MARGINS[metric]
                    low,high=record['ci95']
                    record['noninferior_at_provisional_margin'] = bool(
                        low >= -margin if metric in ('macro_f1','qwk') else high <= margin)
            result[family].append(dict(after=after,before=before,metrics=metrics))
        for outcomes in (comparison.CORE,comparison.SUPPORTING):
            comparison.holm([row['metrics'][metric] for row in result[family] for metric in outcomes])
        print('Matched family',family,len(members),'complete',flush=True)
    write_json(output/'matched-comparisons.json',dict(draws=FACTOR_DRAWS,seed=ANALYSIS_SEED,documents=len(truth),
        families=len(groups),margins=comparison.MARGINS,comparisons=result,
        interpretation='Follow-up factor comparisons. Family intervals condition on the three fits. '
                       'Holm correction joins F1/cost, and separately QWK/UCR/SUCR, within each named family.'),compact=True)


def publish(output):
    """Export aggregates only; detailed predictions, fitted parameters and traces stay local."""
    destination=ROOT/'outputs/publication'
    fixed=read_json(output/'fixed-summary.json')
    write_json(destination/'extended-clean-results.json',dict(
        scope='97 clean configurations, three seeds, three validation-selected checkpoint tracks',
        analysis_code_sha256=file_sha(Path(__file__)),
        documents=816,families=805,resources=read_json(output/'resources.json'),
        verification_counts=read_json(output/'inventory.json')['counts'],
        checkpoint_probe=read_json(output/'checkpoint-agreement.json'),
        ordinal_diagnosis=read_json(output/'ordinal-diagnosis.json'),
        ordinal_development_diagnostics=read_json(output/'ordinal-development-diagnostics-v1.json'),**fixed),compact=True)
    analysis=read_json(output/'policy-analysis.json')
    identifiers={
        key:f'P{i:02d}' for i,key in enumerate(sorted({r['key'] for r in analysis['rows']}),1)}
    rows=[]
    for row in analysis['rows']:
        spec=row['policy']
        rows.append(dict(role=row['role'],policy=identifiers[row['key']],aliases=row['aliases'],
            family=spec['family'],models=spec['models'],decision=spec['decision'],
            fusion=spec.get('fusion'),signal=spec.get('signal'),calibrated=spec['calibrated'],
            max_calls=spec['max_calls'],nominal_budget=spec.get('budget'),gate=spec.get('gate'),
            development=row['development'],metrics=row['metrics'],actual_model_calls=row['actual_model_calls'],
            probability_diagnostics=row['probability_diagnostics'],
            decision_sensitivity=row['decision_sensitivity']))
    measured=[dict(policy=identifiers[r['policy']],family=r['family'],warm_elapsed_ms_per_document=r['warm_elapsed_ms_per_document'],
                   actual_calls=r['actual_calls']) for r in analysis['benchmark']['scenarios']]
    write_json(destination/'adaptive-policy-results.json',dict(
        scope='Original development-selected freeze; 633 reserved assessment and 816 descriptive test-transfer documents',
        development_comparisons=analysis['search_count'],frozen_policies=analysis['frozen_count'],
        search_families=analysis['search_families'],rank_transfer=analysis['rank_transfer'],rows=rows,
        probability_fusion_contrasts=analysis['probability_fusion_contrasts'],
        calibration_summary=analysis['calibration_summary'],
        measured_scenarios=measured,hardware='NVIDIA H100 NVL',measured_documents=32),compact=True)
    dataset=read_json(output/'dataset-analysis.json')
    subgroup_metrics=('accuracy','macro_f1','qwk','nll','ece','ucr','sucr','ocr','mean_realized_cost')
    for row in dataset['subgroups']:
        row['metrics']={key:row['metrics'].get(key) for key in subgroup_metrics}
    write_json(destination/'dataset-behaviour.json',dataset,compact=True)
    write_json(destination/'matched-extension-comparisons.json',read_json(output/'matched-comparisons.json'),compact=True)
    print('Exported reviewed aggregate schemas without document IDs, text, fitted parameters or traces.',flush=True)


def ordinal_diagnosis(output):
    from scipy.special import logit,expit
    arrays=np.load(output/'aligned-predictions.npz',allow_pickle=False)
    fixed=read_json(output/'fixed-summary.json')['rows']
    names=sorted({r['configuration'] for r in fixed if r['aggregation'].startswith('ordinal-')})
    prefix='fixed|clean|fixed|test'
    bounds=[];class_counts=np.zeros(4,dtype=int)
    for name in names:
        for seed in SEEDS:
            key=f'{prefix}|{name}|{seed}';p=arrays[key];chunks=arrays[key+'|chunks']
            q=np.flip(np.cumsum(np.flip(p,axis=1),axis=1),axis=1)[:,1:]
            take=(chunks==1)&(q.min(1)>1e-4)&(q.max(1)<1-1e-4)
            if not take.any():raise ValueError('No unsaturated single-chunk posterior for ordinal diagnosis')
            logits=logit(q[take]);gaps=np.median(logits[:,:-1]-logits[:,1:],axis=0)
            inner=float(np.tanh(gaps.max()/4));outer=float(expit(-gaps.sum()/2))
            counts=np.bincount(p.argmax(1),minlength=4);class_counts+=counts
            bounds.append(dict(configuration=name,seed=seed,gaps=gaps.tolist(),
                inner_probability_upper_bound=inner,outer_modal_lower_bound=outer,
                excludes_middle_modes=bool(inner<outer-1e-5),inner_predictions=int(counts[1:3].sum())))
    # New rules are diagnosed on OOF development only; no new held-out winner is selected.
    manifest,_,_=catalogue(OOF,'oof-encoder')
    truth=np.concatenate([arrays[f'oof|clean|fold-{i}|oof|truth'] for i in range(3)])
    rows=[]
    cost=np.asarray(stage('2.4-oof-policy-learning').COST)
    for name in names:
        p=np.concatenate([arrays[f'oof|clean|fold-{i}|oof|{name}|{SEEDS[0]}'] for i in range(3)])
        q=np.flip(np.cumsum(np.flip(p,axis=1),axis=1),axis=1)[:,1:]
        for rule,action in (('argmax',p.argmax(1)),('ordinal-median',(q>=.5).sum(1)),
                            ('reference-minimum-risk',(p@cost).argmin(1))):
            rows.append(dict(configuration=name,rule=rule,metrics=metric_values(scores(truth,p,decisions=action))))
    gaps=np.asarray([r['gaps'] for r in bounds])
    summary=dict(fits=len(bounds),all_bounds_exclude_middle_modes=all(r['excludes_middle_modes'] for r in bounds),
        observed_class_counts=dict(zip(LABELS,class_counts.tolist())),
        threshold_gap_range=[float(gaps.min()),float(gaps.max())],
        minimum_outer_minus_inner_bound=min(r['outer_modal_lower_bound']-r['inner_probability_upper_bound'] for r in bounds),
        scope='90 fixed ordinal fits, 816 repeated test cases per fit; gap estimates use unsaturated single-chunk posteriors',
        mechanism='At zero initial increments each gap is softplus(0). For gaps g1,g2, each inner probability is at most '
                  'tanh(max(g1,g2)/4); an outer probability is at least sigmoid(-(g1+g2)/2). '
                  'The bound also applies after mean pooling; ordinal maximum selects the largest shared scalar score.')
    write_json(output/'ordinal-diagnosis.json',summary)
    write_json(output/'ordinal-development-diagnostics-v1.json',dict(version=1,source=fingerprint(manifest),
        documents=len(truth),rows=rows,
        interpretation='Exploratory development-only decision-rule diagnosis after observing the ordinal argmax failure. '
                       'No original freeze or checkpoint changes; no new held-out rule selection or evaluation.'))
    print(summary,flush=True)
    for rule in ('argmax','ordinal-median','reference-minimum-risk'):
        selected=[r for r in rows if r['rule']==rule]
        print(rule,{m:float(np.mean([r['metrics'][m] for r in selected]))
                    for m in ('accuracy','macro_f1','ordinal_mae','sucr','ocr','mean_realized_cost')},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','tables','checkpoint-check','matched','policies','dataset','publish','ordinal'))
    parser.add_argument('--output-root',type=Path,default=OUTPUT)
    args=parser.parse_args()
    {'audit':audit,'tables':tables,'checkpoint-check':checkpoint_check,'matched':matched,
     'policies':policies,'dataset':dataset_analysis,'publish':publish,'ordinal':ordinal_diagnosis}[args.action](args.output_root)


if __name__=='__main__':
    main()
