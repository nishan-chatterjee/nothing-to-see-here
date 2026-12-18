#!/usr/bin/env python
"""Describe calibration, correction and review from frozen saved predictions only.

No encoder loading, inference, training, calibration fitting or policy selection.
All new held-out diagnostics are exploratory after inspection of the original study.
"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score
from sensdoc.data import ROOT, LABELS, file_sha, fingerprint, read_json
from sensdoc.scoring import metric_values, scores

SOURCE = ROOT/'outputs/research-analysis'
OOF = ROOT/'outputs/oof-policy-learning/3-fold-assessment'
OUTPUT = ROOT/'outputs/2.8-saved-prediction-analysis'
FRACTIONS = (0., .05, .1, .2, .3, .5, 1.)
SEED = 280016


def stage(name):
    spec = importlib.util.spec_from_file_location('saved_'+name.replace('.', '_').replace('-', '_'), ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [clean(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')


def family_weights(groups, draws):
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.random.default_rng(SEED).multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=draws)
    return counts[:,inverse]


def interval(values):
    values = np.asarray(values); values = values[np.isfinite(values)]
    return np.quantile(values, [.025,.975]).tolist() if len(values) else None


def ratio(a, b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)), np.nan),where=np.asarray(b)>0)


def bins(predicted, observed, weights):
    indices = np.clip(np.searchsorted(np.linspace(0,1,16), predicted, side='left')-1,0,14)
    result=[]
    for k in range(15):
        mask=indices==k
        if not mask.any(): continue
        mass=weights[:,mask].sum(1)
        result.append(dict(bin=k,documents=int(mask.sum()),mean_prediction=float(predicted[mask].mean()),
            observed=float(observed[mask].mean()),ci95=interval(ratio(weights[:,mask]@observed[mask],mass)),
            sparse=bool(mask.sum()<20)))
    return result


def calibration(truth, p, groups, language, weights):
    metrics=metric_values(scores(truth,p));correct=(p.argmax(1)==truth).astype(float)
    result=dict(metrics=metrics,mean_confidence=float(p.max(1).mean()),accuracy=float(correct.mean()),
                top_label=bins(p.max(1),correct,weights),one_vs_rest={},language={},true_class={})
    for c,label in enumerate(LABELS):
        observed=(truth==c).astype(float)
        records=bins(p[:,c],observed,weights)
        result['one_vs_rest'][label]=dict(bins=records,ece=sum(r['documents']*abs(r['observed']-r['mean_prediction']) for r in records)/len(truth))
        mask=truth==c
        result['true_class'][label]=dict(documents=int(mask.sum()),mean_true_class_probability=float(p[mask,c].mean()),
            accuracy=float(correct[mask].mean()),mean_confidence=float(p[mask].max(1).mean()))
    for value in np.unique(language):
        mask=language==value
        result['language'][str(value)]=dict(documents=int(mask.sum()),families=int(len(np.unique(groups[mask]))),
            metrics=metric_values(scores(truth[mask],p[mask])),mean_confidence=float(p[mask].max(1).mean()))
    return result


def transitions(truth, before, after, matrix):
    e0=truth-before;e1=truth-after;c0=matrix[truth,before];c1=matrix[truth,after]
    a,b=before==truth,after==truth
    result=dict(documents=len(truth),base_correct_alternative_wrong=int((a&~b).sum()),
        base_wrong_alternative_correct=int((~a&b).sum()),wrong_different_wrong=int((~a&~b&(before!=after)).sum()),
        no_action_change=int((before==after).sum()),both_correct=int((a&b).sum()),both_wrong=int((~a&~b).sum()),
        disagreement=int((before!=after).sum()),rank_distance_improved=int((abs(e1)<abs(e0)).sum()),
        rank_distance_worsened=int((abs(e1)>abs(e0)).sum()),cost_improved=int((c1<c0).sum()),cost_worsened=int((c1>c0).sum()),
        total_cost_saved=float((c0-c1).sum()),mean_cost_change=float((c1-c0).mean()) if len(truth) else None,
        upward_actions=int((after>before).sum()),downward_actions=int((after<before).sum()),
        action_matrix=np.bincount(4*before+after,minlength=16).reshape(4,4).tolist(),
        signed_error_before={str(k):int((e0==k).sum()) for k in range(-3,4)},
        signed_error_after={str(k):int((e1==k).sum()) for k in range(-3,4)},
        distance_changes={str(k):int((abs(e1)-abs(e0)==k).sum()) for k in range(-3,4)})
    assert sum(result[k] for k in ['base_correct_alternative_wrong','base_wrong_alternative_correct','wrong_different_wrong','no_action_change'])==len(truth)
    for label,check in [('ucr',lambda e:e>0),('sucr',lambda e:e>=2),('ocr',lambda e:e<0)]:
        old,new=check(e0),check(e1)
        result[label]=dict(before=int(old.sum()),after=int(new.sum()),removed=int((old&~new).sum()),introduced=int((~old&new).sum()))
    return result


def with_classes(truth, before, after, matrix):
    result=dict(all=transitions(truth,before,after,matrix),classes={label:transitions(truth[truth==c],before[truth==c],after[truth==c],matrix) for c,label in enumerate(LABELS)})
    for key in ('documents','base_correct_alternative_wrong','base_wrong_alternative_correct','wrong_different_wrong','no_action_change','cost_improved','cost_worsened'):
        assert sum(r[key] for r in result['classes'].values())==result['all'][key]
    return result


def review_curve(truth, base_p, alternative_p, values, weights, matrix):
    base=base_p.argmax(1);alternate=alternative_p.argmax(1);fused=((base_p+alternative_p)/2).argmax(1)
    wrong=base!=truth;loss=matrix[truth,base];severe=truth-base>=2
    order=np.argsort(-values,kind='stable');resampled=weights[:,order]
    preceding=np.cumsum(resampled,axis=1)-resampled;mass=weights.sum(1)
    result=[]
    for fraction in FRACTIONS:
        k=int(round(len(truth)*fraction));take=order[:k];retained=order[k:]
        selected=np.clip(np.round(mass*fraction)[:,None]-preceding,0,resampled)
        sample_errors=selected@wrong[order];sample_all_errors=weights@wrong
        sample_severe=selected@severe[order];sample_loss=selected@loss[order]
        a=base.copy();a[take]=alternate[take]
        f=base.copy();f[take]=fused[take]
        classes={label:dict(documents=int((truth==c).sum()),base_errors=int(wrong[truth==c].sum()),selected=int((truth[take]==c).sum()),
                           selected_errors=int(wrong[take][truth[take]==c].sum()),
                           substitute=transitions(truth[truth==c],base[truth==c],a[truth==c],matrix),
                           average=transitions(truth[truth==c],base[truth==c],f[truth==c],matrix)) for c,label in enumerate(LABELS)}
        result.append(dict(fraction=fraction,selected=k,selected_errors=int(wrong[take].sum()),
            error_precision=float(wrong[take].mean()) if k else None,
            error_recall=float(wrong[take].sum()/wrong.sum()) if wrong.any() else None,
            error_precision_ci95=interval(ratio(sample_errors,selected.sum(1))),
            error_recall_ci95=interval(ratio(sample_errors,sample_all_errors)),
            retained_error_rate=float(wrong[retained].mean()) if len(retained) else None,
            retained_error_ci95=interval(ratio(sample_all_errors-sample_errors,mass-selected.sum(1))),
            selected_severe=int(severe[take].sum()),selected_cost=float(loss[take].sum()),
            cost_capture=float(loss[take].sum()/loss.sum()) if loss.sum() else None,
            alternative_correct_selected=int((alternate[take]==truth[take]).sum()),
            available_rescues=int((wrong[take]&(alternate[take]==truth[take])).sum()),
            substitute=transitions(truth,base,a,matrix),average=transitions(truth,base,f,matrix),classes=classes,
            perfect_review_accuracy_ceiling=float(1-(wrong.sum()-wrong[take].sum())/len(truth)),
            selected_cost_ci95=interval(sample_loss),selected_severe_ci95=interval(sample_severe)))
    return dict(error_auroc=float(roc_auc_score(wrong,values)) if wrong.any() and not wrong.all() else None,
        error_average_precision=float(average_precision_score(wrong,values)) if wrong.any() else None,
        base_errors=int(wrong.sum()),base_severe=int(severe.sum()),base_total_cost=float(loss.sum()),rows=result)


def analyse(output, draws):
    policy=stage('2.4-oof-policy-learning');research=stage('2.6-research-analysis')
    matrix=np.asarray(policy.COST)
    original=list((OOF/'policies').glob('*/frozen-policies.json'))
    assert len(original)==1
    freeze_path=original[0];freeze=read_json(freeze_path);saved=read_json(freeze_path.parent/'results-summary.json')
    assert freeze['frozen'] and not freeze['test_accessed'] and saved['policy_freeze_sha256']==file_sha(freeze_path)
    assert freeze['identity']['implementation_sha256']==file_sha(ROOT/'scripts/2.4-oof-policy-learning.py')
    catalogue=[read_json(p) for p in OOF.glob('encoder-catalogue-*.json') if read_json(p).get('suite')=='full' and not read_json(p).get('fixture')]
    manifest=next(m for m in catalogue if fingerprint(m)==freeze['identity']['source'])
    inventory=read_json(SOURCE/'inventory.json');assert inventory['identity']['oof']==freeze['identity']['source']
    arrays=np.load(SOURCE/'aligned-predictions.npz',allow_pickle=False)
    models=sorted({name for r in freeze['policies'].values() for name in r['policy']['models']})
    temps={name:t for r in freeze['policies'].values() for name,t in r['parameters']['temperature'].items()}
    labels={a:freeze['selections'][a] for a in ('individual/macro-f1','compute','macro-f1','nll','cost','gate/cost','context/cost','utility/cost')}
    aliases={key:alias for alias,key in labels.items()}
    for k in range(2,6):
        for method in ('uniform','weighted','stack','stack-features','vote'):
            key=freeze['reference_controls'].get(f'historical-order/{k}/{method}/argmax/{"raw" if method=="vote" else "cal"}')
            if key: aliases.setdefault(key,f'{k}/{method}')
    result=dict(version=1,scope='Exploratory saved-prediction follow-up; no new model inference, fitting or held-out selection',
        source_freeze_sha256=file_sha(freeze_path),source_cache_sha256=file_sha(SOURCE/'aligned-predictions.npz'),
        analysis_code_sha256=file_sha(Path(__file__)),family_draws=draws,models=models,temperatures=temps,roles={})
    for role in ('assessment','test-transfer'):
        data=research.policy_data(arrays,manifest,role,models);y=data['truth'];n=len(y)
        assert n==saved['results'][role]['documents'];w=family_weights(data['groups'],draws)
        raw={name:softmax(data['logits'][name],axis=1) for name in models}
        calibrated={name:softmax(data['logits'][name]/temps[name],axis=1) for name in models}
        cal={};replays={};policies={};transition={};expected={}
        for key,row in freeze['policies'].items():
            run=policy.run_partition(row['policy'],row['parameters'],data,np.arange(n))
            got=policy.fit_metrics(data,run);reference=saved['results'][role]['policy_metrics'][key]
            for metric in ('macro_f1','accuracy','nll','brier','ece','ucr','sucr','ocr','mean_realized_cost'):
                assert np.isclose(got[metric],reference[metric],atol=2e-7,rtol=2e-6),(role,key,metric)
            replays[key]=run
            if key in aliases:
                alias=aliases[key];policies[alias]=dict(metrics=reference,models=row['policy']['models'],specification=row['policy'],
                    mean_calls=float(run['call_count'].mean()),actual_calls=int(run['call_count'].sum()),
                    initial_to_final=with_classes(y,run['initial'],run['actions'],matrix),
                    called_subset=with_classes(y[run['call_count']>1],run['initial'][run['call_count']>1],run['actions'][run['call_count']>1],matrix))
                if alias in ('macro-f1','nll','cost','gate/cost','utility/cost'):
                    cal[alias]=calibration(y,run['probability'],data['groups'],data['language'],w)
                    risk=(run['probability']*matrix[:,run['actions']].T).sum(1)
                    observed=matrix[y,run['actions']]
                    expected[alias]=dict(expected=float(risk.mean()),observed=float(observed.mean()),
                        difference_ci95=interval((w@(observed-risk))/w.sum(1)),bins=bins(risk/27,observed/27,w))
        for name in models:
            for variant,ps in [('raw',raw),('temperature',calibrated)]:
                cal[name+'|'+variant]=calibration(y,ps[name],data['groups'],data['language'],w)
        for before in models:
            for after in models:
                if before==after:continue
                transition[before+' -> '+after]=with_classes(y,raw[before].argmax(1),raw[after].argmax(1),matrix)
        detection={}
        cases=[('historical',freeze['history_order'][0],freeze['history_order'][1]),
               ('best-individual',freeze['policies'][labels['individual/macro-f1']]['policy']['models'][0],freeze['history_order'][1])]
        hist=np.stack([raw[name] for name in freeze['history_order']]);mean=hist.mean(0)
        js=-np.sum(mean*np.log(np.clip(mean,1e-12,1)),axis=1)+np.mean(np.sum(hist*np.log(np.clip(hist,1e-12,1)),axis=2),axis=0)
        for case,base_name,other in cases:
            p=raw[base_name];actions=p.argmax(1)
            signals={signal:policy.signal(signal,p,actions,data['lengths'],np.zeros(n)) for signal in ('confidence','entropy','margin','risk','severe')}
            if case=='historical':signals['five-model-disagreement']=js
            detection[case]=dict(base=base_name,alternative=other,signals={name:review_curve(y,p,raw[other],values,w,matrix) for name,values in signals.items()})
        utility=[]
        key=labels['utility/cost'];row=freeze['policies'][key];run=replays[key];first=row['policy']['models'][0]
        p=calibrated[first];features=policy.soft_features(p,data['lengths']);initial=policy.decision(p,row['policy']['decision'])
        from scipy.stats import spearmanr
        for name in row['policy']['models'][1:]:
            mask=run['calls'].get(name,np.zeros(n,bool));after=policy.decision((p+calibrated[name])/2,row['policy']['decision'])
            estimate=policy.linear(row['parameters']['utility'][name],features);gain=matrix[y,initial]-matrix[y,after]
            corr=spearmanr(estimate[mask],gain[mask]).statistic if mask.sum()>2 and np.ptp(gain[mask])>0 else None
            utility.append(dict(action=name,selected=int(mask.sum()),mean_predicted_gain=float(estimate[mask].mean()) if mask.any() else None,
                mean_realised_gain=float(gain[mask].mean()) if mask.any() else None,spearman=corr,
                selected_transitions=with_classes(y[mask],initial[mask],after[mask],matrix)))
        result['roles'][role]=dict(documents=n,families=len(np.unique(data['groups'])),calibration=cal,policies=policies,
            pairwise=transition,detection=detection,expected_risk=expected,utility=utility,
            class_support=dict(Counter(str(LABELS[v]) for v in y)))
        print(role,n,'documents;',len(transition),'directed model comparisons;',len(cal),'posterior diagnostics;',len(replays),'original policies reproduced',flush=True)
    # Original cross-validated development metrics: no refitting of calibrators.
    development=read_json(freeze_path.parent/'development-search.json')
    result['development_individuals']=[row for row in development['candidates'] if row['policy']['family']=='individual' and row['policy']['models'][0] in models]
    write(output/'aggregate-diagnostics.json',result)
    print('Wrote aggregate diagnostics only:',output/'aggregate-diagnostics.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['analyse'])
    p.add_argument('--output-root',type=Path,default=OUTPUT)
    p.add_argument('--draws',type=int,default=500)
    args=p.parse_args();analyse(args.output_root,args.draws)


if __name__=='__main__':main()
