"""Publish aggregate AES checkpoints from private ZIPs and rebuild the evidence workbook."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/skripsi'
GROUP = ROOT / 'eksperimen/03_tiga_input_multi_trait'
ARCHIVE = GROUP / 'output/checkpoints'
BOOK = DOCS / 'Register_Bukti_AES_MultiTrait.xlsx'
COMMON = (
    'DATA ROBERTA BGEM3 FUSION HEAD ATTENTION REL MSE OPTIM LR DROP BATCH STOP SPLIT '
    'SEED WORG WISI CHECK ENS CUES MET TPE GATE'
).split()
CONFIG_GROUPS = {
    'GATE53':'fusion_router_scope',
    'FUS51':'fusion_mode',
    'CONS52':'consistency_weight',
    'WEIGHT50': 'class_loss_ratios selection_criterion',
    'CAL49': 'thresholds threshold_grid_min threshold_grid_max threshold_grid_step threshold_selection',
    'JOINT47': 'total_loss_weight fusion_layer_norm simple_hidden simple_dropout',
    'HPO48': 'total_head_lr optuna_version',
    'LORA47': 'lora lora_r lora_alpha lora_dropout lora_lr',
    'DATA': 'expected_rows dataset_version traits',
    'ROBERTA': 'roberta',
    'BGEM3': 'bge bge_batch',
    'FUSION': 's3_fusion fusion_variant',
    'HEAD': 'head_type trait_hidden',
    'ORD32': 'ordinal_loss_weight ordinal_temperature',
    'EMA31': 'ema_maximum_decay ema_offset inference_weights',
    'TG33': 'trait_gate',
    'ABL34': 'inter_trait_attention',
    'DIST40': 'output_parameterization distribution_ce_weight',
    'PACK43': 'trait_specific_paths trait_module_lr',
    'ABLORG44': 'organization_path_enabled',
    'CTRL46':'teacher_enabled pairwise_enabled e45_gpu_user_reported',
    'PAIR45': 'teacher_model teacher_revision teacher_max_tokens teacher_pairs_per_trait teacher_min_confidence pairwise_weight pairwise_temperature pairwise_every',
    'MOE45': 'moe_shared_experts moe_width moe_lr',
    'MECHCE42': 'distribution_ce_traits',
    'CTXQUERY39': 'rubric_query_condition',
    'LANGLR38': 'rubric_language_lr',
    'RUBLR37': 'rubric_lr',
    'CONTROL36': 'runtime_control',
    'RUB35': 'rubric_attention rubric_query_dim rubric_heads rubric_dropout rubric_descriptors_sha256',
    'TPE': 'hpo_recipe_trial hpo_recipe_archive_sha256',
    'E43PATH': 'scalar_mix_layers scalar_mix_gamma_initial bigru_hidden scalar_mix_per_trait',
    'REL': 'trait_corr_threshold trait_relation_weight',
    'OPTIM': 'weight_decay warmup_ratio gradient_clip',
    'LR': 'encoder_lr s3_encoder_lr projection_lr head_lr s3_mlp_lr s3_layers_lr',
    'DROP': 'dropout s3_mlp_dropout',
    'BATCH': 'micro_batch effective_batch roberta_max_length roberta_overlap bge_max_length bge_overlap context_max_tokens question_max_tokens',
    'STOP': 'epochs early_stopping_patience',
    'SPLIT': 'folds test_fraction split_seed split_candidates',
    'SEED': 'seed',
    'WORG': 'organization_loss_ratio',
    'WISI': 'isi_loss_ratio',
    'CHECK': 'checkpoint_rmse_margin',
    'CUES': 'task_evidence',
}
CONFIG = {key: decision for decision, keys in CONFIG_GROUPS.items() for key in keys.split()}
SETTINGS = {
    'MOE_SHARED_EXPERTS': 'moe_shared_experts', 'MOE_WIDTH': 'moe_width', 'MOE_LR': 'moe_lr',
    'TEACHER_MODEL':'teacher_model','TEACHER_REVISION':'teacher_revision','TEACHER_MAX_TOKENS':'teacher_max_tokens',
    'TEACHER_PAIRS_PER_TRAIT':'teacher_pairs_per_trait','TEACHER_MIN_CONFIDENCE':'teacher_min_confidence',
    'E45_GPU_USER_REPORTED':'e45_gpu_user_reported','PAIRWISE_WEIGHT':'pairwise_weight','PAIRWISE_TEMPERATURE':'pairwise_temperature','PAIRWISE_EVERY':'pairwise_every',
    'TRAIT_MODULE_LR': 'trait_module_lr',
    'DISTRIBUTION_CE_WEIGHT': 'distribution_ce_weight',
    'EPOCHS': 'epochs', 'EARLY_STOPPING_PATIENCE': 'early_stopping_patience',
    'TRAIN_SEED': 'seed', 'TRAIN_SEEDS': 'seed', 'SPLIT_SEED': 'split_seed', 'FOLDS': 'folds',
    'TEST_FRACTION': 'test_fraction', 'MICRO_BATCH': 'micro_batch', 'EFFECTIVE_BATCH': 'effective_batch',
    'ENCODER_LR': 's3_encoder_lr', 'S3_MLP_LR': 's3_mlp_lr', 'S3_LAYERS_LR': 's3_layers_lr',
    'PROJECTION_LR': 'projection_lr', 'DROPOUT': 'dropout', 'S3_MLP_DROPOUT': 's3_mlp_dropout',
    'WEIGHT_DECAY': 'weight_decay', 'WARMUP_RATIO': 'warmup_ratio', 'GRADIENT_CLIP': 'gradient_clip',
    'ROBERTA_MAX_TOKENS': 'roberta_max_length', 'BGE_MAX_TOKENS': 'bge_max_length',
    'WINDOW_OVERLAP': 'roberta_overlap', 'CONTEXT_MAX_TOKENS': 'context_max_tokens',
    'QUESTION_MAX_TOKENS': 'question_max_tokens', 'ORGANIZATION_LOSS_RATIO': 'organization_loss_ratio',
    'CHECKPOINT_RMSE_MARGIN': 'checkpoint_rmse_margin',
}
# Export only identified tab/column combinations. Never copy any individual prediction sheet.
METRIC_COLUMNS = 'fold pilihan skenario epoch epoch_terpilih n trait RMSE Pearson QWK macro_QWK proporsi_di_luar_skala'.split() + ['Gwet AC2']
LOW_COLUMNS = ['fold', 'pilihan', 'skenario', 'bagian', 'trait', 'skor_terendah', 'n_label_terendah',
               'n_terdeteksi', 'proporsi_terdeteksi', 'jumlah label 1', '1 benar', '1 salah jadi 2',
               '2 salah jadi 1', 'skor di atas 1 salah jadi 1']
HPO_COLUMNS = ('trial status RMSE encoder_lr aux_lr mlp_dropout weight_decay warmup_ratio best_epoch '
               'elapsed_seconds anchor retry_of seed mean_cv_RMSE epoch_refit pooled_OOF_RMSE macro_QWK').split()
TABS = {
    'Ringkasan CV': 'skenario fold_selesai jumlah_fold jawaban_OOF mean_cv_RMSE epoch_refit'.split(),
    'E25 vs E23 per Trait': ['trait', 'metrik', 'E25 1x (B)', 'E23 2x (B)', 'delta E23 minus E25'],
    'E25 vs E23 Ringkasan': ['konfigurasi', 'RMSE rata-rata fold', 'macro QWK rata-rata fold',
                            'label isi 1', 'isi 1 terdeteksi', 'label 2–4 ke 1'],
    'E27 vs E25 per Trait': ['trait', 'metrik', 'E27 E43 (B)', 'E25 kontrol (B)', 'delta E27 minus E25'],
    'E27 vs E25 Ringkasan': ['konfigurasi', 'RMSE rata-rata fold', 'macro QWK rata-rata fold',
                            'label isi 1', 'isi 1 terdeteksi', 'label 2–4 ke 1'],
    'E28 vs E25 per Trait': ['trait', 'metrik', 'E28 ScalarMix (B)', 'E25 kontrol (B)', 'delta E28 minus E25'],
    'E28 vs E25 Ringkasan': ['konfigurasi', 'RMSE rata-rata fold', 'macro QWK rata-rata fold',
                            'label isi 1', 'isi 1 terdeteksi', 'label 2–4 ke 1'],
    'ScalarMix Checkpoint B': ['fold', 'trait', 'Indeks Layer RoBERTa', 'Layer ke-', 'Logit', 'Bobot Softmax', 'Bobot Awal', 'Gamma'],
    'E29 vs E28 per Trait': ['trait', 'metrik', 'E29 (B)', 'Pembanding (B)', 'delta E29 minus pembanding'],
    'E29 vs E25 per Trait': ['trait', 'metrik', 'E29 (B)', 'Pembanding (B)', 'delta E29 minus pembanding'],
    'E30 vs E29 per Trait': ['trait', 'metrik', 'E30 (B)', 'Pembanding (B)', 'delta E30 minus pembanding'],
    'E30 vs E28 per Trait': ['trait', 'metrik', 'E30 (B)', 'Pembanding (B)', 'delta E30 minus pembanding'],
    'E30 vs E25 per Trait': ['trait', 'metrik', 'E30 (B)', 'Pembanding (B)', 'delta E30 minus pembanding'],
    'E31 vs E29 per Trait': ['trait', 'metrik', 'E31 (B)', 'Pembanding (B)', 'delta E31 minus pembanding'],
    'E31 vs E28 per Trait': ['trait', 'metrik', 'E31 (B)', 'Pembanding (B)', 'delta E31 minus pembanding'],
    'E31 vs E25 per Trait': ['trait', 'metrik', 'E31 (B)', 'Pembanding (B)', 'delta E31 minus pembanding'],
    'E31 vs E29 per Fold': ['fold', 'E31 epoch', 'E29 epoch', 'E31 RMSE', 'E29 RMSE',
                            'E31 macro QWK', 'E29 macro QWK', 'delta RMSE', 'delta macro QWK'],
    'Diagnostik EMA': ['fold', 'epoch', 'RMSE online', 'RMSE EMA', 'update EMA', 'decay EMA', 'checkpoint A', 'checkpoint B'],
    'E32 vs E31 per Trait': ['trait', 'metrik', 'E32 (B)', 'Pembanding (B)', 'delta E32 minus pembanding'],
    'E32 vs E28 per Trait': ['trait', 'metrik', 'E32 (B)', 'Pembanding (B)', 'delta E32 minus pembanding'],
    'E32 vs E25 per Trait': ['trait', 'metrik', 'E32 (B)', 'Pembanding (B)', 'delta E32 minus pembanding'],
    'E32 vs E31 per Fold': ['fold', 'E32 epoch', 'E31 epoch', 'E32 RMSE', 'E31 RMSE',
                            'E32 macro QWK', 'E31 macro QWK', 'delta RMSE', 'delta macro QWK'],
    'Loss Distribusi': ['fold','epoch','train_weighted_mse_scaled','train_ce_normalized','train_ce_contribution','train_total_loss','ce_isi','ce_organisasi','ce_kebahasaan','ce_mekanik'],
    'Audit Tokenizer Offset': ['fold','encoder_tokenizer','offset_mode','answer_id_parity'],
    'Diagnostik Jalur B': ['fold','trait','active','residual_norm'],
    'MoE Validasi B': ['fold', 'trait', 'expert', 'n', 'weight_mean', 'weight_std',
                       'weight_min', 'weight_max', 'router_entropy_mean', 'hidden_l2_mean',
                       'residual_l2_mean', 'residual_to_hidden_l2_mean', 'zero_hidden_n',
                       'residual_weight_norm'],
    'Status Kontrol':['fold','teacher_executed','pairwise_enabled','pairwise_weight','e45_gpu_user_reported'],
    **{f'E46 vs {ref} per Trait':['trait','metrik','E46 (B)','Pembanding (B)','delta E46 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E44','E28','E25')},
    **{f'E46 vs {ref} per Fold':['fold','E46 epoch',f'{ref} epoch','E46 RMSE',f'{ref} RMSE','E46 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E44')},
    'Audit Teacher':['fold','trait','candidates','accepted','low_confidence','order_inconsistent','too_long','agreement_with_training_labels'],
    'Runtime Teacher':['fold','seconds','identity','model','requested_revision','resolved_commit','tokenizer_class','dtype','device','scoring'],
    'Loss Pairwise':['fold','epoch','train_weighted_mse_scaled','pair_loss_mean','pair_loss_contribution','pair_updates','pair_unique','train_total_loss'],
    **{f'E45 vs {ref} per Trait':['trait','metrik','E45 (B)','Pembanding (B)','delta E45 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E44','E28','E25')},
    **{f'E45 vs {ref} per Fold':['fold','E45 epoch',f'{ref} epoch','E45 RMSE',f'{ref} RMSE','E45 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E44')},
    'Aktivasi Residual B': ['fold','trait','active','n','hidden_l2_mean','residual_l2_mean','ratio_valid_n','zero_hidden_n','ratio_l2_mean','ratio_l2_std','ratio_l2_max'],
    **{f'E44 vs {ref} per Trait': ['trait','metrik','E44 (B)','Pembanding (B)','delta E44 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E42','E43','E28','E25')},
    **{f'E44 vs {ref} per Fold': ['fold','E44 epoch',f'{ref} epoch','E44 RMSE',f'{ref} RMSE','E44 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E42','E43')},
    'Scaler Fitur Fold': ['fold','feature','training_mean','training_std','n_training'],
    **{f'E43 vs {ref} per Trait': ['trait','metrik','E43 (B)','Pembanding (B)','delta E43 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E42','E28','E25')},
    **{f'E43 vs {ref} per Fold': ['fold','E43 epoch',f'{ref} epoch','E43 RMSE',f'{ref} RMSE','E43 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E42')},
    **{f'E42 vs {ref} per Trait': ['trait','metrik','E42 (B)','Pembanding (B)','delta E42 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41','E28','E25')},
    **{f'E42 vs {ref} per Fold': ['fold','E42 epoch',f'{ref} epoch','E42 RMSE',f'{ref} RMSE','E42 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E41')},
    **{f'E41 vs {ref} per Trait': ['trait','metrik','E41 (B)','Pembanding (B)','delta E41 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E40','E28','E25')},
    **{f'E41 vs {ref} per Fold': ['fold','E41 epoch',f'{ref} epoch','E41 RMSE',f'{ref} RMSE','E41 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39','E40')},
    **{f'E40 vs {ref} per Trait': ['trait','metrik','E40 (B)','Pembanding (B)','delta E40 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E39','E28','E25')},
    **{f'E40 vs {ref} per Fold': ['fold','E40 epoch',f'{ref} epoch','E40 RMSE',f'{ref} RMSE','E40 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38','E39')},
    'Loss Ordinal': ['fold', 'epoch', 'MSE weighted', 'ordinal BCE', 'ordinal contribution', 'total loss'],
    'E33 vs E31 per Trait': ['trait', 'metrik', 'E33 (B)', 'Pembanding (B)', 'delta E33 minus pembanding'],
    'E33 vs E28 per Trait': ['trait', 'metrik', 'E33 (B)', 'Pembanding (B)', 'delta E33 minus pembanding'],
    'E33 vs E25 per Trait': ['trait', 'metrik', 'E33 (B)', 'Pembanding (B)', 'delta E33 minus pembanding'],
    'E33 vs E31 per Fold': ['fold', 'E33 epoch', 'E31 epoch', 'E33 RMSE', 'E31 RMSE',
                            'E33 macro QWK', 'E31 macro QWK', 'delta RMSE', 'delta macro QWK'],
    'E34 vs E31 per Trait': ['trait', 'metrik', 'E34 (B)', 'Pembanding (B)', 'delta E34 minus pembanding'],
    'E34 vs E28 per Trait': ['trait', 'metrik', 'E34 (B)', 'Pembanding (B)', 'delta E34 minus pembanding'],
    'E34 vs E25 per Trait': ['trait', 'metrik', 'E34 (B)', 'Pembanding (B)', 'delta E34 minus pembanding'],
    'E34 vs E31 per Fold': ['fold', 'E34 epoch', 'E31 epoch', 'E34 RMSE', 'E31 RMSE',
                            'E34 macro QWK', 'E31 macro QWK', 'delta RMSE', 'delta macro QWK'],
    'E35 vs E31 per Trait': ['trait', 'metrik', 'E35 (B)', 'Pembanding (B)', 'delta E35 minus pembanding'],
    'E35 vs E28 per Trait': ['trait', 'metrik', 'E35 (B)', 'Pembanding (B)', 'delta E35 minus pembanding'],
    'E35 vs E25 per Trait': ['trait', 'metrik', 'E35 (B)', 'Pembanding (B)', 'delta E35 minus pembanding'],
    'E35 vs E31 per Fold': ['fold', 'E35 epoch', 'E31 epoch', 'E35 RMSE', 'E31 RMSE',
                            'E35 macro QWK', 'E31 macro QWK', 'delta RMSE', 'delta macro QWK'],
    'Ketepatan Kategori': ['pilihan', 'fold', 'trait', 'n', 'benar', 'accuracy', 'balanced_accuracy', 'baseline_majority_accuracy'],
    'Akurasi Empat Trait': ['pilihan', 'fold', 'n', 'empat_trait_benar', 'accuracy_empat_trait'],
    'Diagnostik Rubrik B': ['fold', 'trait', 'residual_norm', 'query_norm', 'context_query_norm'],
    **{f'E36 vs {ref} per Trait': ['trait', 'metrik', 'E36 (B)', 'Pembanding (B)', 'delta E36 minus pembanding'] for ref in ('E31','E35','E28','E25')},
    'E36 vs E31 per Fold': ['fold','E36 epoch','E31 epoch','E36 RMSE','E31 RMSE','E36 macro QWK','E31 macro QWK','delta RMSE','delta macro QWK'],
    'Runtime AMP': ['fold','epoch','amp_dtype','gpu_name','bf16_supported','grad_scaler_enabled','amp_skipped_steps'],
    **{f'E37 vs {ref} per Trait': ['trait','metrik','E37 (B)','Pembanding (B)','delta E37 minus pembanding'] for ref in ('E31','E35','E36','E28','E25')},
    **{f'E37 vs {ref} per Fold': ['fold','E37 epoch',f'{ref} epoch','E37 RMSE',f'{ref} RMSE','E37 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36')},
    **{f'E38 vs {ref} per Trait': ['trait','metrik','E38 (B)','Pembanding (B)','delta E38 minus pembanding'] for ref in ('E31','E35','E36','E37','E28','E25')},
    **{f'E38 vs {ref} per Fold': ['fold','E38 epoch',f'{ref} epoch','E38 RMSE',f'{ref} RMSE','E38 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37')},
    'Pembagian LR': ['fold','group','learning_rate','parameters'],
    **{f'E39 vs {ref} per Trait': ['trait','metrik','E39 (B)','Pembanding (B)','delta E39 minus pembanding'] for ref in ('E31','E35','E36','E37','E38','E28','E25')},
    **{f'E39 vs {ref} per Fold': ['fold','E39 epoch',f'{ref} epoch','E39 RMSE',f'{ref} RMSE','E39 macro QWK',f'{ref} macro QWK','delta RMSE','delta macro QWK'] for ref in ('E31','E35','E36','E37','E38')},
    'Performa per Kategori': ['pilihan','trait','label','n','mean_prediction','RMSE','recall','squared_error_share'],
    'Gate Validasi B': ['fold', 'checkpoint', 'trait', 'n', 'gate mean', 'gate std',
                       'gate min', 'gate max', 'weight norm', 'bias'],
    'Progres Fold': 'fold RMSE epoch_terpilih epoch_dijalankan menit_training'.split(),
    'Riwayat Training': (
        'fold skenario epoch validation_RMSE train_mse_scaled train_weighted_mse_scaled train_relation_loss '
        'train_total_loss best_epoch_so_far epochs_without_improvement optimizer_steps active_lr_steps amp_skipped_steps validation_online_RMSE ema_updates ema_decay train_ordinal_bce pair_loss_mean pair_loss_contribution pair_updates pair_unique'
    ).split(),
    'Isi 1 Latih dan Validasi B': ['fold', 'bagian', 'jumlah jawaban', 'label 1',
                                 'label 1 terdeteksi', 'label 2–4 salah jadi 1'],
    'Bobot Fitur Isi B': ['fold', 'lokasi_sekolah', 'pelaku', 'kejadian', 'waktu', 'rumah_tanpa_sekolah'],
}
TABS.update({name: METRIC_COLUMNS for name in (
    'CV per Fold dan Trait', 'CV OOF per Trait', 'Test per Trait', 'Matriks Metrik CV dan Test',
    'Pilihan Checkpoint', 'A B per Fold dan Trait', 'OOF A B per Trait', 'Ringkasan Test A B',
    'Test A B per Trait', 'Metrik Validasi per Epoch',
)})
TABS['Matriks Metrik CV dan Test'] = METRIC_COLUMNS + ['bagian']
TABS.update({name: LOW_COLUMNS for name in (
    'Skor Terendah', 'Kesalahan Skor Rendah', 'Kesalahan Skor Rendah OOF', 'Kesalahan Skor Rendah Test',
)})
TABS.update({name: ['fold', 'skor', 'n_training', 'bobot_loss']
             for name in ('Bobot Loss Organisasi', 'Bobot Loss Isi')})
TABS.update({name: HPO_COLUMNS for name in ('HPO Trials', 'HPO Konfirmasi', 'HPO Stabilitas')})
TABS.update({f'CM_{split}_{trait}': ['aktual', 'prediksi_1', 'prediksi_2', 'prediksi_3', 'prediksi_4']
             for split in ('OOF', 'Test') for trait in ('isi', 'organisasi', 'kebahasaan', 'mekanik')})
JOINT_METRICS = ('candidate stage output n rubric_min rubric_max rubric_range NRMSE NMAE '
                 'accuracy_tolerance_half_range RMSE MAE Pearson QWK QWK_undefined AC2 '
                 'correct_category_count correct_tolerance_05_count accuracy_category accuracy_tolerance_05 '
                 'balanced_accuracy_present_classes majority_baseline_accuracy').split()
TABS.update({name: JOINT_METRICS for name in ('Metrik OOF dan Test', 'Metrik Total100')})
TABS.update({name: JOINT_METRICS for name in ('Metrik Utama per Trait', 'Metrik Subtotal Tambahan', 'Metrik Total100 Tambahan')})
E50_QUALITY = 'candidate stage macro_QWK_4traits normalized_RMSE_4traits n_answers n_trait_scores correct_trait_scores accuracy_mean_traits joint_correct_answers macro_balanced_accuracy refit_epochs'.split()
TABS.update({name: E50_QUALITY for name in ('Ringkasan Utama', 'Kandidat OOF')})
TABS['Bobot per Fold'] = 'candidate fold stage trait label n_training ratio_1_to_2 weight'.split()
TABS['Recall per Skor'] = 'candidate stage output variant trait label support recall'.split()
TABS['Metrik Per Trait'] = 'stage variant trait n RMSE_raw Pearson_raw QWK AC2 accuracy_category correct_count balanced_accuracy recall_1 recall_2'.split()
TABS['Ringkasan'] = 'stage variant scope n_answers n_trait_scores correct_trait_scores accuracy_mean_traits joint_correct_answers macro_QWK macro_balanced_accuracy'.split()
TABS['Confusion Biner'] = 'candidate stage variant trait guru_1_pred_1 guru_1_pred_2 guru_2_pred_1 guru_2_pred_2'.split()
TABS.update({name: 'trait threshold QWK AC2 accuracy_category correct_count balanced_accuracy recall_1 recall_2'.split()
             for name in ('Ambang Terpilih', 'Grid OOF Fit')})
TABS['HPO Trials'] = list(dict.fromkeys(TABS['HPO Trials'] + 'candidate origin normalized_RMSE_5outputs macro_QWK_4traits joint_correct_4traits n_answers refit_epochs s3_encoder_lr s3_mlp_lr total_head_lr s3_mlp_dropout'.split()))
TABS['Seleksi'] = list(dict.fromkeys('candidate objective refit_epochs'.split() + E50_QUALITY))
TABS['Riwayat CV'] = 'candidate fold epoch loss trait_loss subtotal_loss ema_updates validation_normalized_RMSE_5outputs validation_macro_QWK_4traits validation_normalized_RMSE_4traits validation_QWK_undefined_fallback'.split()
RUN_FIELDS = (
    'rows connected_groups development_rows test_rows split_sha256 notebook_code_sha256 training_code_sha256 notebook_code_id '
    'error_metric_scale comparable_tolerance_fraction '
    'source_sha256 fold_selesai selection_scope cv_is_post_selection test_previously_inspected_in_research '
    'test_dipakai_untuk_seleksi_epoch test_dievaluasi test_ensemble kriteria_early_stopping e23_seed44_source_sha256 e25_seed44_source_sha256 e28_source_sha256 e29_source_sha256 e31_source_sha256 inference_weights'
).split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def aggregate_tables(book):
    exported = {}
    for name, fields in TABS.items():
        if name not in book:
            continue
        rows = iter(book[name].values)
        header = next(rows)
        selected = [(i, value) for i, value in enumerate(header) if value in fields]
        if not selected:
            continue
        exported[name] = [{value: row[i] if i < len(row) else None for i, value in selected} for row in rows]
    return exported


def ingest(run_id, path):
    if not re.fullmatch(r'E\d+[A-Z]?(?:[-_][A-Za-z0-9]+)*', run_id):
        raise ValueError(f'ID run tidak sah: {run_id}')
    raw = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        manifest_path, = [n for n in archive.namelist() if Path(n).name == 'manifest.json']
        manifest = json.loads(archive.read(manifest_path))
        tables, info, checksums, joint_configs = {}, {}, {}, []
        for item in manifest['workbooks']:
            name = item['file']
            if name not in ('04_Prediksi_dan_Evaluasi.xlsx', '05_Riwayat_Pelatihan.xlsx', '05_Kalibrasi_Ambang.xlsx'):
                continue
            path_in_zip, = [n for n in archive.namelist() if Path(n).name == name]
            content = archive.read(path_in_zip)
            if sha(content) != item['sha256'] or len(content) != item['bytes']:
                raise ValueError(f'Workbook gagal verifikasi manifest: {name}')
            checksums[name] = item['sha256']
            book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            try:
                if name.startswith('04'):
                    info = dict(list(book['Info'].values)[1:])
                elif 'Konfigurasi' in book:
                    rows = iter(book['Konfigurasi'].values)
                    header = next(rows)
                    joint_configs = [dict(zip(header, row)) for row in rows]
                tables.update(aggregate_tables(book))
            finally:
                book.close()
    calibration = info.get('experiment') == 'E49_S3_ThresholdCalibration'
    if calibration:
        if set(checksums) != {'04_Prediksi_dan_Evaluasi.xlsx', '05_Kalibrasi_Ambang.xlsx'}:
            raise ValueError('Kalibrasi E49 membutuhkan kedua workbook 04/05.')
        expected = {'Metrik Per Trait': 16, 'Ringkasan': 8, 'Recall per Skor': 40,
                    'Confusion Biner': 12, 'Ambang Terpilih': 3, 'Grid OOF Fit': 297}
        if any(len(tables.get(name, [])) != count for name, count in expected.items()) or info.get('test_evaluated') is not True:
            raise ValueError('Arsip E49 harus memuat fit kalibrator dan test lengkap.')
        thresholds = json.loads(info['thresholds'])
        if set(thresholds) != {'organisasi', 'kebahasaan', 'mekanik'}:
            raise ValueError('E49 harus memuat tiga ambang binary.')
        if thresholds != {row['trait']: row['threshold'] for row in tables['Ambang Terpilih']}:
            raise ValueError('Ambang Info dan tabel E49 berbeda.')
        counts = {row['stage']: row['n_answers'] for row in tables['Ringkasan']
                  if row['scope'] == 'FOUR_TRAITS' and row['variant'] == 'KALIBRASI'}
        if set(counts) != {'OOF_CALIBRATOR_FIT', 'TEST_EXPLORATORY'}:
            raise ValueError('Tahap fit/test E49 tidak lengkap.')
        safe_fields = ('code parent_E48_training_code parent_model dataset_sha256 rubric_sha256 split_sha256 '
                       'source_archive_sha256 selection_sha256 encoder_training_performed raw_scores_changed '
                       'RMSE_Pearson_unchanged Isi_subtotal_total100_unchanged OOF_is_calibrator_fit_data '
                       'independent_calibration_validation test_previously_inspected_in_research '
                       'test_used_for_threshold_selection claim_scope test_evaluated').split()
        payload = {'run': run_id, 'experiment': info['experiment'],
            'source': {'name': path.name, 'sha256': sha(raw), 'workbook_sha256': checksums},
            'metadata': {**{key: info[key] for key in safe_fields if key in info},
                         'notebook_code_sha256': info['code'],
                         'development_rows': counts['OOF_CALIBRATOR_FIT'], 'test_rows': counts['TEST_EXPLORATORY']},
            'config': {'thresholds': thresholds, 'threshold_grid_min': 1.01, 'threshold_grid_max': 1.99,
                       'threshold_grid_step': 0.01,
                       'threshold_selection': 'maximum per-trait OOF QWK; ties closest to1.50 then lower threshold'},
            'tables': tables}
        target = ARCHIVE / f'{run_id}.json'
        content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if target.exists() and target.read_text() != content:
            raise ValueError(f'Arsip {run_id} sudah ada dengan isi berbeda.')
        target.write_text(content, encoding='utf-8')
        return
    single_fusion = info.get('experiment') in tuple(f'E{n}_S3_WeightedMSE_FourTraitQWK' for n in (51, 52, 53))
    joint = single_fusion or info.get('experiment') in ('E47_S1S2S3_JointTraitTotal', 'E48_S3_Bayesian_JointTraitTotal', 'E50_S3_WeightedMSE_FourTraitQWK')
    if len(checksums) != 2 or (not joint and 'Ringkasan CV' not in tables):
        raise ValueError('Arsip membutuhkan workbook 04–05 yang lengkap.')
    if joint:
        expected_configs = 1 if single_fusion else 6 if info['experiment'].startswith('E47_') else 3 if info['experiment'].startswith('E50_') else 8
        expected_selections = 6 if expected_configs == 6 else 1
        if len(joint_configs) != expected_configs or len(tables.get('Seleksi', [])) != expected_selections:
            raise ValueError('Jumlah konfigurasi/seleksi joint tidak lengkap.')
        def safe(config):
            result = {k: v for k, v in config.items() if k in CONFIG and v is not None}
            if isinstance(result.get('class_loss_ratios'), str):
                result['class_loss_ratios'] = json.loads(result['class_loss_ratios'])
            for encoder in ('roberta', 'bge'):
                if encoder in result:
                    spec = json.loads(result[encoder]) if isinstance(result[encoder], str) else result[encoder]
                    result[encoder] = {k: spec[k] for k in ('checkpoint', 'revision') if k in spec}
            return result
        candidates = [{'candidate': c['candidate'], 'config': safe(c),
                       'runtime': {k: c[k] for k in ('accelerator_name', 'bf16_supported', 'python_version', 'runtime_versions') if k in c}}
                      for c in joint_configs]
        common = {k: v for k, v in candidates[0]['config'].items()
                  if all(c['config'].get(k) == v for c in candidates)}
        for candidate in candidates:
            fits = [r for r in tables.get('Riwayat CV', []) if r['candidate'] == candidate['candidate']]
            if {r['fold'] for r in fits} != set(range(1, 6)):
                raise ValueError('Lima fold eksperimen belum lengkap.')
        payload = {'run': run_id, 'experiment': info['experiment'],
            'source': {'name': path.name, 'sha256': sha(raw), 'workbook_sha256': checksums},
            'metadata': {**{k: info[k] for k in RUN_FIELDS if k in info},
                         **({k: info[k] for k in ('primary_evaluation_unit','subtotal_total100_are_auxiliary',
                             'primary_metric_is_not_total100','selection_criterion','test_claim_scope',
                             'test_evaluated','test_used_for_selection','OOF_used_for_model_selection',
                             'independent_multiseed_confirmation','parent_E48_training_code',
                             'parent_E48_checkpoint_sha256','selection_sha256','rubric_descriptors_sha256',
                             'dataset_sha256') if k in info} if expected_configs == 3 else {}),
                         'notebook_code_sha256': info.get('notebook_code_sha256', info['code']),
                         'training_code_sha256': info.get('training_code_sha256', info['code'])},
            'config': common, 'candidate_configurations': candidates, 'tables': tables}
        target = ARCHIVE / f'{run_id}.json'
        content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        if target.exists() and target.read_text() != content:
            raise ValueError(f'Arsip {run_id} sudah ada dengan isi berbeda.')
        target.write_text(content, encoding='utf-8')
        return
    config = json.loads(info['final_config'])
    safe_config = {key: config[key] for key in CONFIG if key in config}
    for encoder in ('roberta', 'bge'):
        if encoder in safe_config:
            safe_config[encoder] = {key: safe_config[encoder][key] for key in ('checkpoint', 'revision')
                                    if key in safe_config[encoder]}
    if int(config['folds']) != tables['Ringkasan CV'][0].get('fold_selesai', config['folds']):
        raise ValueError('Arsip checkpoint harus berasal dari run dengan fold lengkap.')
    payload = {
        'run': run_id, 'experiment': config['experiment'],
        'source': {'name': path.name, 'sha256': sha(raw), 'workbook_sha256': checksums},
        'metadata': {key: info[key] for key in RUN_FIELDS if key in info},
        'config': safe_config, 'tables': tables,
    }
    target = ARCHIVE / f'{run_id}.json'
    content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if target.exists() and target.read_text() != content:
        raise ValueError(f'Arsip {run_id} sudah ada. Pakai ID baru untuk hasil yang berbeda.')
    target.write_text(content, encoding='utf-8')


def sheet(book, title, columns, rows, widths):
    tab = book.create_sheet(title)
    tab.append(columns)
    for row in rows:
        tab.append([json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                    for value in row])
        for cell in tab[tab.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = 's'
                if cell.value.startswith('https://') and ' ' not in cell.value:
                    cell.hyperlink = cell.value
                    cell.style = 'Hyperlink'
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            if tab.max_row % 2 == 0:
                cell.fill = PatternFill('solid', fgColor='EEF4F9')
    for cell in tab[1]:
        cell.fill = PatternFill('solid', fgColor='173554')
        cell.font = Font(bold=True, color='FFFFFF')
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    tab.row_dimensions[1].height = 30
    for i, width in enumerate(widths, 1):
        tab.column_dimensions[get_column_letter(i)].width = width
    tab.freeze_panes = 'B2'
    tab.auto_filter.ref = tab.dimensions
    return tab


def references(name):
    with (DOCS / 'bukti' / name).open(encoding='utf-8', newline='') as stream:
        headers, *rows = csv.reader(stream, delimiter='\t')
    if any(len(row) != len(headers) for row in rows) or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f'Tabel sumber tidak valid: {name}')
    return headers, rows


def notebook_index():
    notes = {}
    for path in sorted((GROUP / 'notebooks').glob('AES_Reset_E*.ipynb')):
        prefix = re.match(r'AES_Reset_(E\d+[A-Z]?)_', path.name)
        if not prefix:
            continue
        if 'Konfirmasi_Seed' in path.name:
            run_id = prefix[1] + '-' + path.stem.split('_')[-1]
        elif 'E14_S1_S2_Banding' in path.name:
            run_id = 'E14-S1S2'
        elif 'E41_Lanjut_Refit_Test_Prediksi' in path.name:
            run_id = 'E41-Final'
        else:
            run_id = prefix[1]
        raw = path.read_bytes()
        notes[run_id] = (path.relative_to(ROOT).as_posix(), json.loads(raw), sha(raw))
    return notes


def inventory(notebook):
    results = {}
    for cell in notebook['cells']:
        role = cell.get('metadata', {}).get('aes_multitrait_role', '')
        if role not in ('hyperparameters', 'base_settings', 'prepare', 'pilot_settings'):
            continue
        source = ''.join(cell['source'])
        if role == 'pilot_settings':
            for field, value in re.findall(r'^([A-Z][A-Z0-9_]+)\s*=\s*([^#\n]+)', source, re.M):
                if field in ('MODEL_ID', 'MODEL_REVISION', 'DEVICE', 'BATCH', 'MAX_TOKENS', 'AUDIT_THRESHOLD', 'REQUIRED_CRITERIA',
                             'DOC_STRIDE', 'MAX_ANSWER_TOKENS', 'REVIEW_SEED', 'REVIEW_PER_FOLD'):
                    results[field] = (value.strip(), 'pilot_nli', role)
        elif role in ('hyperparameters', 'base_settings'):
            for field, value in re.findall(r'^([A-Z][A-Z0-9_]+)\s*=\s*([^#\n]+)', source, re.M):
                if field in SETTINGS or re.search('LOSS|DROPOUT|GATE|ATTENTION|WARMUP|CLIP|SEED|LR|BATCH|TOKENS', field):
                    results[field] = (value.strip(), SETTINGS.get(field, field.lower()), role)
        elif role == 'prepare':
            for field, value in re.findall(r"['\"]([a-z_]+)['\"]:\s*([^,\n}]+)", source):
                if field in CONFIG:
                    results[field] = (value.strip(), field, role)
    return results


def project_url(path, branch='codex/aes-referensi-checkpoint'):
    return f'https://github.com/MalikHariyanto/Automated_Essay_Scoring/blob/{branch}/{path}'


def build_workbook():
    book = Workbook()
    book.remove(book.active)
    folders = notebook_index()
    records = {path.stem: json.loads(path.read_text()) for path in ARCHIVE.glob('E*.json')}
    paper_headers, papers = references('paper.tsv')
    decision_headers, decisions = references('keputusan.tsv')
    ids = {row[0] for row in papers}
    for row in decisions:
        if row[4] and set(row[4].split('; ')) - ids:
            raise ValueError(f'ID rujukan tidak dikenal: {row[0]}')
    sheet(book, 'Mulai', ['Bagian', 'Cara membaca'], [
        ('Cakupan', 'Seri reset multi-trait di katalog repo. Nilai run diambil dari workbook yang tersedia. Konfigurasi historis tanpa ZIP dicatat sebagai deklarasi notebook.'),
        ('Filter literatur', 'Jendela 28 Nov 2021–28 Nov 2026. SJR berbasis Scopus Q1–Q3 atau SINTA 1–2 dan relevansi langsung multi-trait diperiksa terpisah. Bukti SJR adalah level venue; indeks setiap artikel belum dicek lewat Scopus.'),
        ('Bukti SJR', 'Snapshot sjrdata f7ed827, kolom tahun publikasi venue, Source ID dan kategori. Tahun/bidang tercantum pada tiap paper.'),
        ('Nilai lokal', 'Seed, LR, ambang, rasio bobot dan dimensi tidak dibenarkan hanya dengan judul paper. Lihat kolom asal angka, argumen, keluaran lokal dan batas.'),
        ('Checkpoints', 'Tiap JSON menyimpan tabel agregat, checksum workbook/ZIP, konfigurasi efektif, dan jejak versi. OOF dan test dibedakan.'),
        ('Konfirmasi E23', 'E21-B adalah checkpoint pembanding test S3 pada saat register dibuat. Status seed 44 mengikuti tab Peta notebook dan arsip run.'),
        ('Pembaruan', 'Tambah sumber dan keputusan ke TSV, arsipkan hasil agregat dengan builder, periksa data privat dan commit bersama notebook atau hasil terbaru.'),
    ], [25, 110])
    paper_tab = sheet(book, 'Paper dan indeks', paper_headers, papers, [10, 12, 36, 56, 42, 38, 20, 12, 40, 32, 42, 58, 62])
    decision_tab = sheet(book, 'Keputusan dan inisiasi', decision_headers, decisions, [12, 31, 54, 46, 20, 46, 60, 38])
    for tab in (paper_tab, decision_tab):
        for i in range(2, tab.max_row + 1):
            tab.row_dimensions[i].height = 74

    headers, rows = references('checkpoint.tsv')
    tab = sheet(book, 'Keputusan checkpoint', headers, rows, [23, 36, 80, 74])
    for i in range(2, tab.max_row + 1):
        tab.row_dimensions[i].height = 44
    notebooks, configured, actual, by_run, metrics, overview, hpo, low_scores = [], [], [], [], [], [], [], []
    extra = {
        'E17D': ('eksperimen/03_tiga_input_multi_trait/output/E17D_2026-11-25/README.md', 'codex/aes-referensi-checkpoint'),
        'E17E': ('eksperimen/03_tiga_input_multi_trait/notebooks/AES_Reset_E17E_Lanjut_Konfirmasi_dan_Test.ipynb', 'codex/e17e-optuna-gpu'),
        'E18A': ('eksperimen/03_tiga_input_multi_trait/README.md', 'codex/e18a-isi-bge-relevance'),
    }
    for run in sorted(set(folders) | set(records) | set(extra), key=lambda r: (int(re.match(r'E(\d+)', r)[1]), r)):
        archive = records.get(run)
        if run in folders:
            path, notebook, fingerprint = folders[run]
            intro = ''.join(notebook['cells'][0]['source']).splitlines()[0].lstrip('# ')
            link = project_url(path, 'codex/e40-distribusi-kategori') if run == 'E40' else project_url(path)
            if run == 'E46': link=project_url(path,'codex/e46-no-pairwise-control')
            if run == 'E47': link=project_url(path,'codex/e47-joint-trait-total')
            if run == 'E48': link=project_url(path,'codex/e48-s3-bayesian')
            if run == 'E49': link=project_url(path,'codex/e49-s3-threshold')
            if run in ('E51','E52'):link=project_url(path,'codex/fusion-next-candidates')
            if run == 'E53':link=project_url(path,'codex/e53-trait-gated-concat')
            if run == 'E54':link=project_url(path,'codex/e54-multitrait-weighted-ce')
            if run == 'E55':link=project_url(path,'codex/e55-multitrait-minority-ce')
            if run == 'E56':link=project_url(path,'codex/e56-multitrait-bge-branch-dropout')
            if run == 'E50': link=project_url(path,'codex/e50-s3-weighted-mse')
            if run == 'E41-Final': link=project_url(path,'codex/aes-finalisasi')
            if run == 'E45':
                branch = 'codex/e45-trait-moe' if 'Trait_MoE' in path else 'codex/e45-teacher-audit'
                link = project_url(path, branch)
            if run == 'E44': link = project_url(path, 'codex/e44-ablasi-organisasi')
            if run == 'E43': link = project_url(path, 'codex/e43-empat-jalur-trait')
            if run == 'E42': link = project_url(path, 'codex/e42-ce-khusus-mekanik')
            if run == 'E41': link = project_url(path, 'codex/e41-distribusi-mse')
            code_hash = notebook.get('metadata', {}).get('aes_standalone', {}).get('code_sha256')
            for field, (value, key, role) in inventory(notebook).items():
                pilot_decision = {'E24B': 'NLI4', 'E24C': 'SPANQA'}.get(run, 'NLI')
                decision = pilot_decision if key == 'pilot_nli' else CONFIG.get(key, 'Lihat kode')
                if run == 'E28' and key in ('scalar_mix_layers', 'scalar_mix_gamma_initial'):
                    decision = 'SMIX4'
                if run == 'E29' and key.startswith('scalar_mix'):
                    decision = 'SMIXTRAIT'
                if run == 'E30' and key in ('hpo_recipe_trial', 'hpo_recipe_archive_sha256', 's3_encoder_lr',
                                           's3_mlp_lr', 's3_layers_lr', 'projection_lr', 'head_lr',
                                           's3_mlp_dropout', 'weight_decay', 'warmup_ratio'):
                    decision = 'TRIAL60TRANSFER'
                if run == 'E25' and key == 'isi_loss_ratio':
                    decision = 'PAIR44'
                if run=='E46' and key=='pairwise_weight':decision='CTRL46'
                if run == 'E41' and key in ('output_parameterization','distribution_ce_weight'):
                    decision = 'CEABL41'
                if run == 'E42' and key in ('distribution_ce_weight','distribution_ce_traits'):
                    decision = 'MECHCE42'
                configured.append((run, field, value, decision, role, link))
        else:
            default = (None, None)
            path, branch = extra.get(run, default)
            intro, fingerprint, code_hash = run, None, None
            link = project_url(path, branch) if path else None
        status = ('Hasil terarsip' if archive else 'Menunggu ZIP seed 44' if run == 'E23-Seed44'
                  else 'Hasil pilot terarsip' if run == 'E24' and (ARCHIVE / 'E24/Ringkasan_Pilot_NLI.json').exists()
                  else 'Hasil pilot terarsip' if run == 'E24B' and (ARCHIVE / 'E24B/Ringkasan_Pilot_Empat_Unsur.json').exists()
                  else 'Hasil pilot terarsip' if run == 'E24C' and (ARCHIVE / 'E24C/Ringkasan_Pilot_Ekstraksi_Bukti.json').exists()
                  else 'Arsip repo sebelumnya' if run in ('E1','E2','E3','E4','E17D')
                  else 'Dinonaktifkan' if run == 'E18A' else 'Resep tersedia')
        notebooks.append((run, intro, status, link, fingerprint, code_hash))
        if not archive:
            continue
        source = archive['source']
        meta = archive['metadata']
        result_branch = ('codex/e45-trait-moe' if run in ('E45', 'E46') else
                         'codex/e48-s3-bayesian' if run in ('E47', 'E48') else
                         'codex/e49-s3-threshold' if run == 'E49' else
                         'codex/e50-s3-weighted-mse' if run == 'E50' else 'codex/aes-referensi-checkpoint')
        result_link = project_url((ARCHIVE / f'{run}.json').relative_to(ROOT).as_posix(), result_branch)
        run_code = meta.get('notebook_code_sha256')
        if run == 'E14' and run_code == 'bbf4d90cd070913fd39fa2b86abc3ac2873443929d40e04390d28dd324a756a4':
            link = project_url('notebooks/multitrait_reset/AES_Reset_E14_S1_S2_S3_MultiTrait.ipynb',
                               '2f2690e6a78cf47fd7efcf6db115fd4507a8a18a')
            code_status = 'Cocok dengan revisi historis'
        elif code_hash and run_code:
            code_status = 'Hash cocok' if code_hash == run_code else 'Hash berbeda'
        else:
            code_status = 'Identitas kode dari laporan'
        by_run.append((run, archive['experiment'], source['name'], source['sha256'],
                       meta.get('split_sha256'), meta.get('notebook_code_sha256', meta.get('notebook_code_id')),
                       code_status, result_link, link))
        for key, value in archive['config'].items():
            actual.append((run, key, value, CONFIG[key], result_link))
        tables = archive['tables']
        for row in tables.get('Metrik Utama per Trait', []):
            metrics.append((run, row['stage'], None, row['candidate'], row['output'], row['n'],
                            row['RMSE'], row['Pearson'], row['QWK'], row['AC2'], result_link))
        for row in tables.get('Ringkasan Utama', []):
            overview.append((run, row['stage'] + ' / FOUR_TRAITS / normalized RMSE4', row['candidate'],
                             row['normalized_RMSE_4traits'], row['macro_QWK_4traits'], row['n_answers'], result_link))
        for row in tables.get('Metrik Per Trait', []):
            metrics.append((run, row['stage'], row['variant'], None, row['trait'], row['n'],
                            row['RMSE_raw'], row['Pearson_raw'], row['QWK'], row['AC2'], result_link))
        for row in tables.get('Ringkasan', []):
            overview.append((run, row['stage'] + ' / ' + row['scope'], row['variant'], None,
                             row['macro_QWK'], row['n_answers'], result_link))
        for row in tables.get('Confusion Biner', []):
            low_scores.append((run, 'Confusion Biner', row.get('variant'), row.get('candidate'), None, row['stage'], row['trait'],
                               row['guru_1_pred_1'] + row['guru_1_pred_2'], row['guru_1_pred_1'],
                               row['guru_2_pred_1'], row['guru_2_pred_1'], result_link))
        for row in tables.get('Metrik OOF dan Test', []):
            metrics.append((run, row['stage'], None, row['candidate'], row['output'], row['n'],
                            row['RMSE'], row['Pearson'], row['QWK'], row['AC2'], result_link))
        for row in tables.get('Seleksi', []) if run == 'E47' else []:
            four = [r['QWK'] for r in tables['Metrik OOF dan Test'] if r['candidate'] == row['candidate']
                    and r['stage'] == 'OOF' and r['output'] in ('isi', 'organisasi', 'kebahasaan', 'mekanik')]
            overview.append((run, 'OOF normalized RMSE 5 outputs', row['candidate'], row['objective'],
                             sum(four)/len(four) if four else None, meta.get('development_rows'), result_link))
        for name in ('CV OOF per Trait', 'OOF A B per Trait', 'Test per Trait', 'Test A B per Trait'):
            if name == 'CV OOF per Trait' and 'OOF A B per Trait' in tables:
                continue
            for row in tables.get(name, []):
                metrics.append((run, name, *(row.get(key) for key in
                              ('pilihan', 'skenario', 'trait', 'n', 'RMSE', 'Pearson', 'QWK', 'Gwet AC2')), result_link))
        for row in tables.get('Ringkasan CV', []):
            choices = tables.get('Pilihan Checkpoint', [])
            for choice in sorted({r['pilihan'] for r in choices}) if choices else [None]:
                fit = [r for r in choices if r['pilihan'] == choice]
                qwks = [r['macro_QWK'] for r in fit if r.get('macro_QWK') is not None]
                overview.append((run, 'CV · mean fold', choice or row.get('skenario'),
                                 sum(r['RMSE'] for r in fit) / len(fit) if fit else row['mean_cv_RMSE'],
                                 sum(qwks)/len(qwks) if qwks else None, meta.get('development_rows'), result_link))
        for row in tables.get('Ringkasan Test A B', []):
            overview.append((run, 'Test · ensemble', row['pilihan'], row['RMSE'], row['macro_QWK'], row['n'], result_link))
        for name in ('Skor Terendah', 'Kesalahan Skor Rendah OOF',
                     'Kesalahan Skor Rendah Test', 'Isi 1 Latih dan Validasi B'):
            for row in tables.get(name, []):
                low_scores.append((run, name, row.get('pilihan'), row.get('skenario'), row.get('fold'),
                                   row.get('bagian'), row.get('trait', 'isi'),
                                   row.get('jumlah label 1', row.get('label 1', row.get('n_label_terendah'))),
                                   row.get('1 benar', row.get('label 1 terdeteksi', row.get('n_terdeteksi'))),
                                   row.get('label 2–4 salah jadi 1', row.get('skor di atas 1 salah jadi 1')),
                                   row.get('2 salah jadi 1'), result_link))
        for name in ('HPO Trials', 'HPO Konfirmasi', 'HPO Stabilitas'):
            for row in tables.get(name, []):
                keys = ('trial', 'seed', 'status', 'RMSE', 'mean_cv_RMSE', 'macro_QWK', 'encoder_lr',
                        'aux_lr', 'mlp_dropout', 'weight_decay', 'warmup_ratio', 'best_epoch', 'epoch_refit')
                hpo.append((run, name, *(row.get(key) for key in keys)))

    sheet(book, 'Peta notebook', ['Run', 'Rancangan di notebook', 'Status', 'Kode', 'SHA-256 file', 'Hash kode'], notebooks, [18, 69, 26, 34, 67, 67])
    sheet(book, 'Setelan notebook', ['Run', 'Variabel', 'Nilai atau ekspresi kode', 'ID keputusan', 'Cell', 'Kode'], configured, [18, 28, 40, 20, 25, 36])
    sheet(book, 'Konfigurasi run aktual', ['Run', 'Parameter', 'Nilai efektif', 'ID keputusan', 'Arsip'], actual, [18, 28, 66, 20, 36])
    sheet(book, 'Checkpoint dan checksum', ['Run', 'Eksperimen', 'ZIP sumber', 'SHA-256 ZIP', 'SHA-256 split',
          'Identitas kode run', 'Verifikasi kode', 'Arsip JSON', 'Notebook'], by_run, [18, 40, 54, 67, 67, 67, 28, 36, 36])
    sheet(book, 'Ringkasan hasil', ['Run', 'Bagian', 'Checkpoint / skenario', 'RMSE', 'Macro QWK', 'N', 'Arsip'], overview, [18, 26, 16, 16, 16, 12, 36])
    sheet(book, 'Empat metrik per trait', ['Run', 'Bagian', 'Checkpoint', 'Skenario', 'Trait', 'N', 'RMSE', 'Pearson', 'QWK',
          'Gwet AC2', 'Arsip'], metrics, [18, 24, 15, 13, 18, 10, 16, 16, 16, 16, 36])
    sheet(book, 'Deteksi skor rendah', ['Run', 'Tabel', 'Checkpoint', 'Skenario', 'Fold', 'Bagian', 'Trait',
          'N label rendah', 'Terdeteksi', 'Label 2–4 ke 1', 'Label 2 ke 1', 'Arsip'],
          low_scores, [18, 30, 16, 12, 10, 16, 16, 16, 16, 18, 16, 38])
    sheet(book, 'Bukti pencarian HPO', ['Run', 'Tahap', 'Trial', 'Seed', 'Status', 'RMSE pencarian', 'Mean CV RMSE',
          'Macro QWK', 'Encoder LR', 'Aux LR', 'Dropout', 'Weight decay', 'Warmup', 'Best epoch',
          'Epoch refit'], hpo, [16, 21, 12, 12, 16, 20, 20, 16, 18, 18, 16, 16, 16, 16, 16])
    joint_rows = [(run, c['candidate'], key, value) for run, record in records.items()
                  for c in record.get('candidate_configurations', []) for key, value in c['config'].items()]
    if joint_rows:
        sheet(book, 'Joint per kandidat aktual', ['Run', 'Kandidat', 'Parameter', 'Nilai efektif'],
              joint_rows, [18, 44, 33, 65])
    calibration_rows = [(run, row['trait'], row['threshold'], row['QWK'], row['recall_1'], row['recall_2'],
                         'OOF dipakai fitting kalibrator, bukan validasi independen; test lama eksploratif')
                        for run, record in records.items() for row in record['tables'].get('Ambang Terpilih', [])]
    if calibration_rows:
        sheet(book, 'Kalibrasi kategori E49', ['Run', 'Trait', 'Ambang', 'QWK OOF fit', 'Recall 1 fit', 'Recall 2 fit', 'Batas'],
              calibration_rows, [18, 24, 16, 20, 20, 20, 85])
    e47_summary = DOCS / 'bukti/e47/recipe_summary.json'
    if e47_summary.exists():
        recipe_rows = [(r['candidate'], key, value,
                        'Transfer S3 Trial60, bukan HPO S1/S2' if r['scenario'] != 'S3'
                        else 'Resep E41 + adaptasi lokal; LoRA bukan angka optimum paper')
                       for r in json.loads(e47_summary.read_text()) for key, value in r.items()]
        sheet(book, 'Resep E47 per kandidat', ['Kandidat', 'Parameter', 'Nilai', 'Provenance dan batas'],
              recipe_rows, [44, 33, 60, 80])
    e50_summary = DOCS / 'bukti/e50/recipe_summary.json'
    if e50_summary.exists():
        declared = json.loads(e50_summary.read_text())
        recipe_rows = [(r['candidate'], r['class_loss_ratios'], declared['selection_criterion'],
                        declared['ratios_provenance'], declared['status']) for r in declared['candidates']]
        sheet(book, 'Resep E50 deklarasi', ['Kandidat', 'Rasio Org Lang Mech', 'Kriteria seleksi', 'Provenance', 'Status'],
              recipe_rows, [34, 27, 66, 75, 65])
    book.save(BOOK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', nargs=2, action='append', default=[], metavar=('RUN', 'PRIVATE_ZIP'))
    args = parser.parse_args()
    for run, path in args.archive:
        ingest(run, Path(path))
    build_workbook()


if __name__ == '__main__':
    main()
