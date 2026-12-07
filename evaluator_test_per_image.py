"""Non-destructive test evaluator that saves per-image binary metrics."""
import csv
import os
import numpy as np
import torch
from .evaluator import CDEvaluator

class CDEvaluatorTestPerImage(CDEvaluator):
    def __init__(self, args, dataloader):
        super().__init__(args, dataloader)
        self.test_rows = []
        self.test_metrics_dir = os.path.join(self.checkpoint_dir, 'test_image_metrics')
        os.makedirs(self.test_metrics_dir, exist_ok=True)

    @staticmethod
    def _metrics(pred, gt):
        # Original conversion retained: it treated ignore labels as foreground.
        # pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
        pred = np.asarray(pred)
        gt = np.asarray(gt)
        if pred.shape != gt.shape:
            raise ValueError('Prediction and label shapes must match.')
        if not np.isin(pred, [0, 1]).all():
            raise ValueError('Predictions must contain binary class IDs 0/1.')
        # Match the original confusion-matrix evaluator: ignore invalid labels.
        valid = (gt >= 0) & (gt < 2)
        if not np.isin(gt[valid], [0, 1]).all():
            raise ValueError('Valid labels must contain integer class IDs 0/1.')
        pred = pred[valid].astype(bool)
        gt = gt[valid].astype(bool)
        if gt.size == 0:
            # An entirely ignored image has no evaluable pixels, not a perfect score.
            return dict(tp=0, tn=0, fp=0, fn=0, precision=float('nan'),
                        recall=float('nan'), f1=float('nan'),
                        iou=float('nan'), oa=float('nan'))
        tp = int((pred & gt).sum()); tn = int((~pred & ~gt).sum())
        fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
        precision = tp / (tp + fp) if tp + fp else (1.0 if tp + fn == 0 else 0.0)
        recall = tp / (tp + fn) if tp + fn else (1.0 if tp + fp == 0 else 0.0)
        # Original incorrect fallback retained for traceability:
        # f1 = 2 * precision * recall / (precision + recall) if precision + recall else 1.0
        # Empty prediction AND empty ground truth: F1=1; any FP/FN with TP=0: F1=0.
        denominator = 2 * tp + fp + fn
        f1 = 2.0 * tp / denominator if denominator > 0 else 1.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        oa = (tp + tn) / (tp + tn + fp + fn) if tp + tn + fp + fn else 1.0
        return dict(tp=tp, tn=tn, fp=fp, fn=fn, precision=precision,
                    recall=recall, f1=f1, iou=iou, oa=oa)

    def _clear_cache(self):
        super()._clear_cache()
        self.test_rows = []

    def _collect_running_batch_states(self):
        super()._collect_running_batch_states()
        pred = torch.argmax(self.G_pred.detach(), dim=1).cpu().numpy()
        gt = self.batch['L'].detach().cpu().numpy()
        if gt.ndim == 4 and gt.shape[1] == 1: gt = gt[:, 0]
        names = self.batch['name']; names = [names] if isinstance(names, str) else names
        for i, name in enumerate(names):
            self.test_rows.append({'name': str(name), **self._metrics(pred[i], gt[i])})

    def _collect_epoch_states(self):
        super()._collect_epoch_states()
        path = os.path.join(self.test_metrics_dir, 'test_image_metrics.csv')
        fields = ['name','tp','tn','fp','fn','precision','recall','f1','iou','oa']
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(self.test_rows)
        if self.test_rows:
            # Original mean retained; undefined all-ignore images must be excluded.
            # summary = {k: float(np.mean([r[k] for r in self.test_rows]))
            #            for k in ['precision','recall','f1','iou','oa']}
            summary = {}
            for k in ['precision', 'recall', 'f1', 'iou', 'oa']:
                values = np.asarray([r[k] for r in self.test_rows], dtype=float)
                values = values[np.isfinite(values)]
                summary[k] = float(values.mean()) if values.size else float('nan')
            np.save(os.path.join(self.test_metrics_dir, 'test_image_metrics_summary.npy'), summary, allow_pickle=True)
            self.logger.write('Saved per-image test metrics to %s (images=%d)\n' % (path, len(self.test_rows)))
