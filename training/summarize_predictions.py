"""Conservative, reference-based scoring of raw VTV model generations."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from metrics import PHRASES, score_tfa


def conclusion(text):
    return re.split(r'conclusion\s*:', text, flags=re.IGNORECASE)[-1].strip().lower()


def selection(text, choices):
    found = set()
    for word, number in {'first': 1, 'second': 2, 'third': 3}.items():
        if re.search(r'\b' + word + r'\b', text):
            found.add(number)
    for number in re.findall(r'\b(?:object|video|option)\s*([123])\b', text):
        found.add(int(number))
    if choices == 3:
        for letter in re.findall(r'\b([abc])\s*\)', text):
            found.add(ord(letter) - ord('a') + 1)
        for letter in re.findall(r'\b(?:object|video|option)\s+([abc])\b', text):
            found.add(ord(letter) - ord('a') + 1)
        if text.strip(' .)') in ('a', 'b', 'c'):
            found.add(ord(text.strip(' .)')) - ord('a') + 1)
    return next(iter(found)) if len(found) == 1 and all(1 <= item <= choices for item in found) else None


def canonical_name(value):
    value = re.sub(r'^(?:is|corresponds to|matches)\s+', '', value.strip())
    value = re.sub(r'^(?:a|an|the)\s+', '', value)
    return re.sub(r'[^a-z0-9]', '', value)


def assignment(text):
    matches = re.findall(r'\b([abc])\)\s*(.*?)(?=(?:,\s*|\s+and\s+)?[abc]\)|$)', text)
    result = {}
    for label, value in matches:
        name = canonical_name(value.rstrip(' ,.;'))
        if label in result and result[label] != name:
            return None
        result[label] = name
    return result if set(result) == {'a', 'b', 'c'} and all(result.values()) else None


def score_conclusion(task, generated, reference):
    predicted = conclusion(generated)
    expected = conclusion(reference)
    if task.endswith('object_sensation_correlation'):
        truth = assignment(expected)
        parsed = assignment(predicted)
    elif task.endswith('surface_feature_distinction') and re.match(r'^(yes|no)\b', expected):
        truth = re.match(r'^(yes|no)\b', expected).group(1)
        choices = set(re.findall(r'\b(?:yes|no)\b', predicted))
        parsed = next(iter(choices)) if len(choices) == 1 and re.match(r'^(?:yes|no)\b', predicted) else None
    else:
        choices = 3 if task.endswith('surface_optimality_identification') else 2
        truth = selection(expected, choices)
        parsed = selection(predicted, choices)
    if truth is None:
        raise ValueError(f'Unparsed reference conclusion: {reference}')
    return dict(correct=parsed is not None and parsed == truth, parse_failed=parsed is None,
                parsed=parsed, expected=truth)


def health(row):
    text, ids = row['generation'], row['token_ids']
    grams = [tuple(ids[index:index + 4]) for index in range(max(0, len(ids) - 3))]
    repeated_fraction = 1 - len(set(grams)) / len(grams) if grams else 0.0
    return dict(empty=not text.strip(), replacement_character='\ufffd' in text,
                length_limit=row['length_limit_reached'] and not row['ended_with_eos'],
                repetitive=repeated_fraction >= 0.3, repeated_4gram_fraction=repeated_fraction)


def property_summary(rows):
    properties = list(PHRASES)
    per_property = {}
    for property_name in properties:
        truth = [row['truth'][property_name] for row in rows]
        predicted = [row['score']['parsed'][property_name] for row in rows]
        recalls, f1s = [], []
        for level in (0, 1, 2):
            tp = sum(a == level and b == level for a, b in zip(truth, predicted))
            fp = sum(a != level and b == level for a, b in zip(truth, predicted))
            fn = sum(a == level and b != level for a, b in zip(truth, predicted))
            support = truth.count(level)
            if support:
                recalls.append(tp / support)
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        per_property[property_name] = dict(
            accuracy=sum(a == b for a, b in zip(truth, predicted))/len(rows),
            balanced_accuracy=sum(recalls)/len(recalls), macro_f1=sum(f1s)/3,
            ordinal_MAE_on_parsed=(sum(abs(a-b) for a, b in zip(truth, predicted) if b is not None) /
                                   sum(b is not None for b in predicted)) if any(b is not None for b in predicted) else None,
            parsed_coverage=sum(b is not None for b in predicted)/len(rows),
        )
    return dict(
        count=len(rows), attribute_accuracy=sum(row['score']['mean_accuracy'] for row in rows)/len(rows),
        all_four_correct=sum(all(row['score']['correct_by_property'].values()) for row in rows)/len(rows),
        complete_parse_rate=sum(not row['score']['parse_failed'] for row in rows)/len(rows),
        by_property=per_property,
    )


def summarize_file(path):
    from server_support import write_json
    from utils.constants_video import RANKS
    predictions = json.loads(Path(path).read_text(encoding='utf-8'))
    scored, task_rows, tfa = [], defaultdict(list), []
    for row in predictions:
        item = dict(row)
        item['health'] = health(row)
        task = row['question_type'].split('_', 1)[1]
        if task == 'tactile_feature_assessment':
            object_name = Path(row['videos'][0]).stem.rsplit('_', 1)[0]
            item['truth'] = {property_name: RANKS[property_name][object_name] for property_name in PHRASES}
            item['score'] = score_tfa(row['generation'], item['truth'])
            item['object'] = object_name
            tfa.append(item)
        else:
            item['score'] = score_conclusion(row['question_type'], row['generation'], row['reference'])
        task_rows[task].append(item)
        scored.append(item)
    summary = dict(count=len(predictions), tasks={})
    for task, values in task_rows.items():
        if task == 'tactile_feature_assessment':
            task_summary = property_summary(values)
            task_summary['by_object'] = {
                object_name: dict(count=sum(row['object'] == object_name for row in values),
                                  attribute_accuracy=sum(row['score']['mean_accuracy'] for row in values if row['object'] == object_name)/sum(row['object'] == object_name for row in values))
                for object_name in sorted({row['object'] for row in values})
            }
        else:
            task_summary = dict(count=len(values), conclusion_accuracy=sum(row['score']['correct'] for row in values)/len(values),
                                parse_failed=sum(row['score']['parse_failed'] for row in values))
        task_summary['health_counts'] = {key: sum(row['health'][key] for row in values)
                                         for key in ('empty', 'replacement_character', 'length_limit', 'repetitive')}
        summary['tasks'][task] = task_summary
    write_json(Path(path).with_name(Path(path).stem + '_scored.json'), scored)
    return summary, tfa


def summarize_pipeline(root):
    from server_support import write_json
    from utils.constants_video import RANKS
    root = Path(root)
    results = root / 'results'
    paths = {}
    stage2 = json.loads((results / 'stage2-validation.json').read_text())
    paths['stage2_validation'] = Path(stage2['predictions'])
    stage3 = json.loads((results / 'stage3-evaluation.json').read_text())
    paths['stage3_test'] = Path(stage3['predictions'])
    paths['stage3_validation'] = paths['stage3_test'].with_name('val_preds.json')
    for name in ('blank_video', 'wrong_video', 'demo'):
        result = json.loads((results / f'stage3-{name}.json').read_text())
        paths[f'stage3_{name}'] = Path(result['predictions'])
    expected_counts = dict(stage2_validation=200, stage3_validation=200, stage3_test=500,
                           stage3_blank_video=50, stage3_wrong_video=50, stage3_demo=3)
    summary, tfa_rows = {}, {}
    for name, path in paths.items():
        summary[name], tfa_rows[name] = summarize_file(path)
        if summary[name]['count'] != expected_counts[name]:
            raise ValueError(f'Incomplete evaluation: {name}')
    for stage in ('stage2', 'stage3'):
        trained = json.loads((results / f'{stage}-full.json').read_text())
        progress = trained['progress']
        if progress['microsteps'] != 10000 or progress['optimizer_updates'] != 625:
            raise ValueError(f'Incomplete training: {stage}')
    objects = json.loads((root / 'data/splits.json').read_text())['objects']['train']
    majority = {property_name: Counter(RANKS[property_name][name] for name in objects).most_common(1)[0][0]
                for property_name in PHRASES}
    summary['majority_baseline'] = dict(levels=majority)
    for split in ('stage3_validation', 'stage3_test'):
        values = tfa_rows[split]
        summary['majority_baseline'][split] = sum(sum(row['truth'][prop] == majority[prop] for prop in PHRASES)/4 for row in values)/len(values)
    normal = summary['stage3_validation']['tasks']['tactile_feature_assessment']['attribute_accuracy']
    summary['visual_controls'] = dict(normal_attribute_accuracy=normal)
    for control in ('blank_video', 'wrong_video'):
        accuracy = summary[f'stage3_{control}']['tasks']['tactile_feature_assessment']['attribute_accuracy']
        summary['visual_controls'][control] = dict(attribute_accuracy=accuracy, normal_minus_control=normal-accuracy)
    summary['scoring_scope'] = 'Conservative English rule scoring; comparison metrics score the final conclusion. Macro-F1 uses labels 0/1/2 and zero for undefined F1. Raw generations are retained.'
    summary['health_metric_scope'] = 'The repeated-4gram threshold is comparable to the earlier 3B TFA evaluation. Multi-video answers can repeat valid property descriptions and trigger this heuristic.'
    write_json(results / 'metric-summary.json', summary)
    return str(results / 'metric-summary.json')


if __name__ == '__main__':
    print(summarize_pipeline(Path(__file__).resolve().parent.parent))
