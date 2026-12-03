"""Build the additional submission documents, each in English and Persian (Word + PDF):

  docs/en|fa/DMS01_technical_documentation   software documentation (architecture, modules, API, deployment, operation)
  docs/en|fa/DMS01_paper                     research paper (two-column PDF)
  docs/en|fa/DMS01_business_plan             business plan

Usage: python3 docs/build_docs.py [results_dir]     (numbers are read from results_dir, default results/full)
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'report'))
from docgen import Doc  # noqa: E402

R = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'results/full')
FIG = ROOT / 'report' / 'fig'
TEAM = {'en': 'Team Momentum: Mahdi Abbasi, Kimiya Yousefi', 'fa': 'تیم مومنتوم (Momentum): مهدی عباسی، کیمیا یوسفی'}
URL = 'https://drowsiness.mahdidev.ir'

M = pd.read_csv(R / 'metrics_lodo.csv')
U = pd.read_csv(R / 'unsafe_adaptation.csv')
B = pd.read_csv(R / 'baselines.csv')
T = pd.read_csv(R / 'timing.csv')
MP = pd.read_csv(R / 'metrics_pairs.csv') if (R / 'metrics_pairs.csv').exists() else None
AT = json.load(open(R / 'adaptation_time.json')) if (R / 'adaptation_time.json').exists() else None
WC = ROOT / 'results' / 'webcam' / 'webcam_eval.csv'


def mean(sc, s, c):
    return M[(M.scenario == sc) & (M.system == s)][c].mean()


def worst(sc, s, c):
    return M[(M.scenario == sc) & (M.system == s)][c].min()


f = lambda x, d=3: '–' if pd.isna(x) else f'{x:.{d}f}'
D = 'D01_new_driver'
us_frame = T.sec_per_frame.mean() * 1e6
u = U.groupby('system')[['recall_first', 'recall_last']].mean()
unsafe_loss = max(0.0, u.loc['adapt_off', 'recall_last'] - u.loc['adaptive', 'recall_last'])
fg = None
if MP is not None and len(MP):
    g = MP[MP.system == 'adaptive']
    fg = g[g.scenario == 'D06_ref_noB'].auroc.mean() - g[g.scenario == 'D06_return'].auroc.mean()
K = dict(
    auc_a=mean(D, 'adaptive', 'auroc'), auc_s=mean(D, 'static', 'auroc'), auc_o=mean(D, 'adapt_off', 'auroc'),
    worst_a=worst(D, 'adaptive', 'auroc'), worst_s=worst(D, 'static', 'auroc'),
    rec_a=mean(D, 'adaptive', 'recall'), far_a=mean(D, 'adaptive', 'far'), far_s=mean(D, 'static', 'far'),
    f1_a=mean(D, 'adaptive', 'macro_f1'), f1_s=mean(D, 'static', 'macro_f1'), prec_a=mean(D, 'adaptive', 'precision'),
    brier_a=mean(D, 'adaptive', 'brier'), afar_a=mean(D, 'adaptive', 'alarm_far'), aprec_a=mean(D, 'adaptive', 'alarm_precision'),
    e75_a=mean('D03_eye_size_0.75', 'adaptive', 'auroc'), e75_s=mean('D03_eye_size_0.75', 'static', 'auroc'),
    e75_o=mean('D03_eye_size_0.75', 'adapt_off', 'auroc'),
    n04_a=mean('D07_noise_0.04', 'adaptive', 'auroc'), n04_s=mean('D07_noise_0.04', 'static', 'auroc'),
    lng_a=mean('D04_long_drowsy', 'adaptive', 'auroc'), lng_s=mean('D04_long_drowsy', 'static', 'auroc'),
    d02_a=mean('D02_start_drowsy', 'adaptive', 'auroc'), d02_s=mean('D02_start_drowsy', 'static', 'auroc'),
    m50_a=mean('D08_missing_0.5', 'adaptive', 'auroc'), m50_s=mean('D08_missing_0.5', 'static', 'auroc'),
)
best_base = B.groupby('system').auroc.mean().max()
WEB = None
if WC.exists():
    _w = pd.read_csv(WC)
    WEB = _w[_w.adaptation == 'on']


# ============================================================================ technical documentation
def tech_doc(lang):
    x = lambda en, fa: fa if lang == 'fa' else en
    d = Doc(lang)
    d.title(x('DMS-01 Adaptive Drowsiness Monitor: technical documentation',
              'پایشگر تطبیقی خواب‌آلودگی راننده (DMS-01): مستندات فنی'))
    d.sub(x(f'Software architecture, modules, interfaces, deployment and operation · {TEAM["en"]} · Azar 1405',
            f'معماری نرم‌افزار، ماژول‌ها، رابط‌ها، استقرار و بهره‌برداری · {TEAM["fa"]} · آذر ۱۴۰۵'))
    d.h(x('1. Purpose and scope', '۱. هدف و دامنه'))
    d.p(x('This document describes the software delivered for challenge DMS-01: the drowsiness-detection library (dms01), '
          'the training and evaluation scripts, and the web prototype with its live webcam test. The method and its '
          'validation are described in the technical report; this document explains how the code is organised, how to run '
          'it, and how its parts talk to each other.',
          'این سند نرم‌افزار تحویلی چالش DMS-01 را شرح می‌دهد: کتابخانهٔ تشخیص خواب‌آلودگی (dms01)، اسکریپت‌های آموزش و '
          'ارزیابی، و نمونهٔ اولیهٔ وب به همراه آزمون زندهٔ وب‌کم. روش و اعتبارسنجی آن در گزارش فنی آمده است؛ این سند توضیح '
          'می‌دهد کد چگونه سازمان‌دهی شده، چگونه اجرا می‌شود و اجزای آن چگونه با هم ارتباط دارند.'))
    d.table([x('Item', 'مورد'), x('Value', 'مقدار')], [
        [x('Language / runtime', 'زبان و محیط اجرا'), x('Python 3.12+ (tested on 3.14), CPU only; browser: any recent Chromium, Firefox or Safari',
                                                       'پایتون ۳٫۱۲ به بالا (آزموده با ۳٫۱۴)، فقط CPU؛ مرورگر: نسخهٔ جدید Chrome، Firefox یا Safari')],
        [x('Core libraries', 'کتابخانه‌های اصلی'), 'numpy, pandas, scikit-learn, LightGBM (requirements.txt)'],
        [x('Report / demo libraries', 'کتابخانه‌های گزارش و دمو'), x('plotly, matplotlib, python-docx; MediaPipe Tasks Vision and Plotly.js bundled for the browser',
                                                                     'plotly، matplotlib، python-docx؛ MediaPipe Tasks Vision و Plotly.js همراه برنامه برای مرورگر')],
        [x('Input', 'ورودی'), x('Eye aspect ratio (EAR) per frame at 30 fps; optional head pitch in the live test',
                               'نسبت ابعاد چشم (EAR) در هر فریم با نرخ ۳۰ فریم بر ثانیه؛ زاویهٔ عمودی سر در آزمون زنده (اختیاری)')],
        [x('Outputs per frame', 'خروجی‌های هر فریم'), x('Drowsiness probability, uncertainty, warning status, adaptation status, calibration parameters, warning history',
                                                        'احتمال خواب‌آلودگی، عدم قطعیت، وضعیت هشدار، وضعیت تطبیق، پارامترهای کالیبراسیون، تاریخچهٔ هشدارها')],
        [x('Deployed prototype', 'نمونهٔ مستقر'), URL],
    ], x('Table 1. Summary.', 'جدول ۱. خلاصه.'))

    d.h(x('2. Repository layout', '۲. ساختار مخزن کد'))
    d.table([x('Path', 'مسیر'), x('Content', 'محتوا')], [
        ['dms01/', x('The library: data loading, quality, features, calibrator, models, pipeline, decision, evaluation, live inference, head-pose gate',
                     'کتابخانه: بارگذاری داده، کیفیت ورودی، ویژگی‌ها، کالیبراتور، مدل‌ها، خط لوله، تصمیم‌گیری، ارزیابی، استنتاج زنده، دروازهٔ وضعیت سر')],
        ['train.py', x('Trains the final system on all four reference drivers and saves models/dms01_system.pkl',
                       'آموزش سامانهٔ نهایی روی هر چهار رانندهٔ مرجع و ذخیره در models/dms01_system.pkl')],
        ['run_eval.py', x('Full evaluation: leave-one-driver-out, scenarios D01–D12, driver pairs, baselines, timing',
                          'ارزیابی کامل: کنار گذاشتن هر راننده، سناریوهای D01 تا D12، جفت رانندگان، مدل‌های پایه، زمان‌سنجی')],
        ['selftest.py', x('Guards: no forbidden inputs, causality, never-suppress, calibrator bounds',
                          'آزمون‌های محافظ: نبود ورودی ممنوع، علّی بودن، عدم سرکوب هشدار، محدودهٔ کالیبراتور')],
        ['eval_webcam.py', x('Re-scores recorded webcam sessions (data/webcam/*.csv) with industry-style metrics',
                             'امتیازدهی دوبارهٔ جلسه‌های ضبط‌شدهٔ وب‌کم با معیارهای صنعتی')],
        ['make_demo.py', x('Builds the web pages (overview, dataset replay) from the evaluation results',
                           'ساخت صفحه‌های وب (نمای کلی، بازپخش داده) از نتایج ارزیابی')],
        ['app_server.py', x('Web server: static pages + live inference API, multi-session', 'سرور وب: صفحه‌ها و API استنتاج زنده، چندکاربره')],
        ['demo/', x('Web app: index.html, replay.html, live.html, assets (CSS, JS, translations, fonts, MediaPipe, Plotly)',
                    'برنامهٔ وب: index.html، replay.html، live.html و منابع (CSS، JS، ترجمه‌ها، قلم، MediaPipe، Plotly)')],
        ['report/, docs/', x('Generators of the technical report and of these documents (Word + PDF, English and Persian)',
                             'سازندهٔ گزارش فنی و این اسناد (Word و PDF، انگلیسی و فارسی)')],
        ['Dockerfile, liara.json', x('Container image and deployment configuration', 'ایمیج کانتینر و پیکربندی استقرار')],
    ], x('Table 2. Repository layout.', 'جدول ۲. ساختار مخزن.'))

    d.h(x('3. Architecture', '۳. معماری'))
    d.p(x('The system is a pipeline of small, causal stages. Every stage uses only past and current frames, so the same code '
          'runs offline over a recording and online frame by frame, with identical results.',
          'سامانه زنجیره‌ای از مراحل کوچک و علّی است. هر مرحله فقط از فریم‌های گذشته و فعلی استفاده می‌کند؛ بنابراین همان کد '
          'هم به‌صورت آفلاین روی یک ضبط و هم به‌صورت برخط فریم‌به‌فریم اجرا می‌شود و نتیجهٔ یکسان می‌دهد.'))
    d.img(ROOT / 'report' / 'arch.png', 11, x('Figure 1. Data flow for one frame. Teal: frozen anchor; purple: self-adapting path; dashed: safety links.',
                                              'شکل ۱. جریان داده برای یک فریم. سبزآبی: مدل لنگر منجمد؛ بنفش: مسیر خودتطبیق؛ خط‌چین: پیوندهای ایمنی.'))
    d.table([x('Stage', 'مرحله'), x('Module', 'ماژول'), x('What it does', 'کارکرد')], [
        [x('Input quality', 'کیفیت ورودی'), 'quality.clean', x('Validity mask (range and spike checks), hold-last cleaning, quality score q over 2 s, gap length',
                                                               'ماسک اعتبار (بازه و جهش)، نگه‌داشتن آخرین مقدار معتبر، امتیاز کیفیت q در ۲ ثانیه، طول شکاف')],
        [x('Features', 'ویژگی‌ها'), 'features', x('Multi-scale causal features of the EAR (0.5–60 s windows): levels, deltas, closures, blinks, PERCLOS',
                                                  'ویژگی‌های علّی چندمقیاسی EAR (پنجره‌های ۰٫۵ تا ۶۰ ثانیه): سطح، تغییرات، بسته‌شدن، پلک‌زدن، PERCLOS')],
        [x('Static anchor', 'لنگر ثابت'), 'DMSSystem.static', x('Frozen LightGBM ensemble on raw EAR features; safety floor and rollback judge',
                                                                 'مجموعهٔ منجمد LightGBM روی ویژگی‌های خام؛ کف ایمنی و داور بازگردانی')],
        [x('Self-calibration', 'خودکالیبراسیون'), 'CalibratorState', x('Label-free driver profile: open level b, closed level c, natural blink rate, confidence w; rollback, soft reset, profile bank',
                                                                      'پروفایل بدون برچسب راننده: سطح باز b، سطح بسته c، نرخ طبیعی پلک‌زدن، اطمینان w؛ بازگردانی، بازنشانی نرم، بانک پروفایل')],
        [x('Adaptive model', 'مدل تطبیقی'), 'DMSSystem.main', x('Frozen LightGBM ensemble on raw + self-calibrated features',
                                                                 'مجموعهٔ منجمد LightGBM روی ویژگی‌های خام و خودکالیبره')],
        [x('Probability calibration', 'کالیبراسیون احتمال'), 'pipeline.Platt', x('Platt scaling fitted on out-of-fold predictions of training drivers',
                                                                                  'مقیاس‌گذاری Platt روی پیش‌بینی‌های خارج از فولد رانندگان آموزشی')],
        [x('Decision', 'تصمیم‌گیری'), 'decision.decide', x('Smoothing, conformal uncertainty, two warning levels, eye-evidence rules, never-suppress',
                                                            'هموارسازی، عدم قطعیت همدیس، دو سطح هشدار، قواعد شواهد چشمی، عدم سرکوب هشدار')],
        [x('Live inference', 'استنتاج زنده'), 'live.LiveSession', x('Incremental version of the whole pipeline for one browser session',
                                                                     'نسخهٔ افزایشی کل خط لوله برای یک جلسهٔ مرورگر')],
        [x('Head-pose gate', 'دروازهٔ وضعیت سر'), 'headpose.HeadGate', x('Live test only: when the driver looks down (for example at a phone), lowered eyelids are not mistaken for closed eyes; '
                                                                            'those moments are left out and a separate LOOKING DOWN warning is shown',
                                                                          'فقط در آزمون زنده: وقتی راننده سرش را پایین می‌اندازد (مثلاً به گوشی نگاه می‌کند)، پلک‌های پایین‌آمده با چشم بسته '
                                                                          'اشتباه گرفته نمی‌شوند؛ این لحظه‌ها کنار گذاشته می‌شوند و هشدار جداگانهٔ «نگاه به پایین» نشان داده می‌شود')],
    ], x('Table 3. Processing stages.', 'جدول ۳. مراحل پردازش.'))

    d.h(x('4. Module reference', '۴. مرجع ماژول‌ها'))
    d.table([x('Module', 'ماژول'), x('Main entry points', 'توابع اصلی'), x('Role', 'نقش')], [
        ['dms01.data', 'load_streams, make_sessions', x('Reads the reference CSV, reinserts missing frames, builds per-driver sessions', 'خواندن CSV مرجع، درج فریم‌های گمشده، ساخت جلسه‌های هر راننده')],
        ['dms01.quality', 'clean', x('Adds valid, ear_c and q columns', 'افزودن ستون‌های valid، ear_c و q')],
        ['dms01.features', 'raw_features, calibrated_features, *_tail', x('Feature tables; *_tail computes only the newest frames for live use', 'جدول ویژگی‌ها؛ نسخهٔ *_tail فقط فریم‌های جدید را برای حالت زنده حساب می‌کند')],
        ['dms01.calibrator', 'CalibratorState, run_calibrator', x('Self-calibration with safety guards; chunked calls equal one batch call', 'خودکالیبراسیون با محافظ‌های ایمنی؛ اجرای تکه‌تکه برابر اجرای یکجا')],
        ['dms01.models', 'Ensemble', x('Bootstrap LightGBM ensemble with predictive spread', 'مجموعهٔ بوت‌استرپ LightGBM با پراکندگی پیش‌بینی')],
        ['dms01.pipeline', 'DMSSystem.fit / predict / save / load', x('Training with inner out-of-fold stages; predict(df, adapt=True|False)', 'آموزش با مراحل درونی خارج از فولد؛ predict(df, adapt=True|False)')],
        ['dms01.decision', 'fit_decision, decide, eye_evidence', x('Warning state machine and alarm reasons', 'ماشین حالت هشدار و دلیل آژیر')],
        ['dms01.augment / scenarios', 'training_augment, single_driver, driver_pair', x('Augmentation and test scenarios from held-out drivers only', 'افزایش داده و سناریوهای آزمون فقط از رانندگان کنارگذاشته')],
        ['dms01.evaluate', 'run_lodo, run_pairs, baselines, measure_adaptation_time', x('Metrics per driver and scenario, unsafe adaptation, forgetting, timing', 'معیارها برای هر راننده و سناریو، تطبیق ناایمن، فراموشی، زمان')],
        ['dms01.live', 'LiveSession.add / infer / reset', x('Online inference for one session; JSON-ready state', 'استنتاج برخط برای یک جلسه؛ خروجی آمادهٔ JSON')],
        ['dms01.headpose', 'HeadGate, apply_gate', x('Head-pitch quality gate for camera use (not part of the scored model)', 'دروازهٔ کیفیت زاویهٔ سر برای دوربین (خارج از مدل ارزیابی‌شده)')],
    ], x('Table 4. Modules.', 'جدول ۴. ماژول‌ها.'))

    d.h(x('5. Configuration parameters', '۵. پارامترهای پیکربندی'))
    d.p(x('All parameters are dataclass fields with defaults; the decision thresholds are fitted on training drivers only and '
          'saved inside the model file.',
          'همهٔ پارامترها فیلدهای dataclass با مقدار پیش‌فرض‌اند؛ آستانه‌های تصمیم فقط روی رانندگان آموزشی برازش می‌شوند و در فایل '
          'مدل ذخیره می‌شوند.'))
    d.table([x('Group', 'گروه'), x('Parameter', 'پارامتر'), x('Default', 'پیش‌فرض'), x('Meaning', 'معنا')], [
        ['CalParams', 'tau_b', '0.9', x('Quantile of the EAR histogram used as the open-eye level b', 'چندک هیستوگرام EAR به‌عنوان سطح چشم باز b')],
        ['CalParams', 'n0', '300', x('Prior strength (frames) during warm-up', 'قدرت پیشین (فریم) در دورهٔ گرم شدن')],
        ['CalParams', 'n0_br', '1800', x('Prior strength (frames) of the personal blink rate; the adaptive model sees blink rate only relative to it',
                                         'قدرت پیشین (فریم) نرخ شخصی پلک‌زدن؛ مدل تطبیقی نرخ پلک‌زدن را فقط نسبت به آن می‌بیند')],
        ['CalParams', 'rb_win / rb_freeze', '900 / 1800', x('Rollback window and learning freeze (frames)', 'پنجرهٔ بازگردانی و توقف یادگیری (فریم)')],
        ['CalParams', 'sw_win / sw_dist / sw_keep', '600 / 0.03 / 0.15', x('Driver-switch detection and soft reset (off inside a live session)', 'تشخیص تعویض راننده و بازنشانی نرم (در جلسهٔ زنده خاموش)')],
        ['DecisionParams', 'max_far → tau_on', x('0.30 → 0.63', '0.30 → 0.63'), x('False-alarm budget on training drivers and the level-1 threshold it gives', 'بودجهٔ هشدار کاذب روی رانندگان آموزشی و آستانهٔ سطح ۱ حاصل از آن')],
        ['DecisionParams', 'hyst, min_dur', '0.05, 15', x('Hysteresis and minimum duration of the level-1 warning', 'پسماند و حداقل مدت هشدار سطح ۱')],
        ['DecisionParams', 'unc_alert', '1.0', x('Uncertain frames warn only at or above the threshold (never suppress, never invent)', 'فریم نامطمئن فقط در آستانه یا بالاتر هشدار می‌دهد (نه سرکوب، نه ساختن هشدار)')],
        ['DecisionParams', 'tau_safe', x('fitted', 'برازشی'), x('Static safety floor', 'کف ایمنی مدل ثابت')],
        ['DecisionParams', 'ev_open / ev_closed_rel', '0.80 / 0.70', x('Eye evidence for the level-2 alarm, relative to the open level', 'شواهد چشمی برای آژیر سطح ۲ نسبت به سطح باز')],
        ['DecisionParams', 'ev_long / ev_closed_frac', '12 / 0.05', x('Only closures ≥ 0.4 s count as evidence (normal blinks never do); share of the last 3 s', 'فقط بسته‌شدن‌های ۰٫۴ ثانیه و بیشتر شاهد شمرده می‌شوند (پلک عادی هرگز)؛ سهم از ۳ ثانیهٔ اخیر')],
        ['DecisionParams', 'micro_rel / micro_frames / micro_gap', '0.55 / 45 / 4', x('Microsleep alarm (1.5 s); EAR ≈ 0 counts as closed; jitter up to 4 frames does not break it', 'آژیر ریزخواب (۱٫۵ ثانیه)؛ EAR نزدیک صفر بسته است؛ لرزش تا ۴ فریم آن را قطع نمی‌کند')],
        ['DecisionParams', 'narrow_rel / narrow_frames', '0.65 / 150', x('Sustained-narrowing alarm (5 s)', 'آژیر تنگ‌ماندن پایدار (۵ ثانیه)')],
        ['headpose', 'DOWN_DEG / HOLD', '12° / 60', x('How far the head must tilt down (degrees) before eye readings are left out; how long (frames, 2 s) before LOOKING DOWN is shown',
       'چند درجه خم شدن سر به پایین تا خوانش چشم کنار گذاشته شود؛ چه مدت (فریم، ۲ ثانیه) تا هشدار «نگاه به پایین» نشان داده شود')],
        ['headpose', 'NOD_REL / REOPEN_REL', '0.45 / 0.60', x('Closed-eye level of a drowsy nod; reopen level that cancels it', 'سطح چشم بسته در چرت سر؛ سطح باز شدن دوباره که آن را لغو می‌کند')],
    ], x('Table 5. Main parameters.', 'جدول ۵. پارامترهای اصلی.'))

    d.h(x('6. Outputs and states', '۶. خروجی‌ها و وضعیت‌ها'))
    d.table([x('Output', 'خروجی'), x('Values', 'مقادیر'), x('Notes', 'توضیح')], [
        [x('Drowsiness probability', 'احتمال خواب‌آلودگی'), '0–1', x('Calibrated, smoothed over about 0.5 s', 'کالیبره و هموارشده در حدود ۰٫۵ ثانیه')],
        [x('Uncertainty', 'عدم قطعیت'), '0–1', x('Ensemble spread, conformal set and data quality', 'پراکندگی مجموعه، مجموعهٔ همدیس و کیفیت داده')],
        [x('Warning status', 'وضعیت هشدار'), x('OK, UNCERTAIN, CHECK DRIVER (level 1), DROWSINESS ALARM (level 2), LOOKING DOWN (live only)',
                                                'عادی، نامطمئن، بررسی راننده (سطح ۱)، هشدار خواب‌آلودگی (سطح ۲)، نگاه به پایین (فقط زنده)'),
         x('Uncertainty can only escalate, never suppress a warning', 'عدم قطعیت فقط می‌تواند هشدار را تشدید کند، نه سرکوب')],
        [x('Adaptation status', 'وضعیت تطبیق'), 'ACTIVE, LIMITED, FROZEN, RESET, OFF', x('Whether and how the calibrator is learning', 'اینکه کالیبراتور یاد می‌گیرد یا نه و چگونه')],
        [x('Calibration parameters', 'پارامترهای کالیبراسیون'), 'b, c, w, profile id', x('Learned open/closed levels, confidence, active profile', 'سطوح باز و بسته، اطمینان، پروفایل فعال')],
        [x('Warning history / events', 'تاریخچهٔ هشدار و رویدادها'), x('list', 'فهرست'), x('Alarm episodes with trigger; adaptation events', 'دوره‌های آژیر با علت؛ رویدادهای تطبیق')],
    ], x('Table 6. Outputs (booklet section 2-2-5).', 'جدول ۶. خروجی‌ها (بخش ۲-۲-۵ دفترچه).'))

    d.h(x('7. Web application and live API', '۷. برنامهٔ وب و API زنده'))
    d.p(x('app_server.py serves the pages in demo/ and a small JSON API. Face landmarks are computed in the visitor\'s browser '
          '(MediaPipe face landmarker); only numbers are sent: the EAR, computed exactly as in the reference dataset (six '
          'landmarks per eye, integer pixel coordinates, mean of both eyes), and the head pitch. No image leaves the browser. '
          'Each browser tab is one session with its own calibrator; sessions are dropped after 5 minutes of inactivity, and at '
          'most 8 run at once (configurable).',
          'app_server.py صفحه‌های پوشهٔ demo/ و یک API کوچک JSON را ارائه می‌کند. نقاط چهره در مرورگر بازدیدکننده محاسبه '
          'می‌شود (MediaPipe)؛ فقط اعداد ارسال می‌شوند: EAR که دقیقاً مانند دادهٔ مرجع محاسبه می‌شود (شش نقطه برای هر چشم، '
          'مختصات صحیح پیکسلی، میانگین دو چشم) و زاویهٔ عمودی سر. هیچ تصویری از مرورگر خارج نمی‌شود. هر زبانهٔ مرورگر یک جلسه '
          'با کالیبراتور مستقل است؛ جلسه پس از ۵ دقیقه بی‌فعالیتی حذف می‌شود و حداکثر ۸ جلسه هم‌زمان اجرا می‌شود (قابل تنظیم).'))
    d.table([x('Endpoint', 'نقطهٔ پایانی'), x('Request', 'درخواست'), x('Response', 'پاسخ')], [
        ['GET /api/health', '–', '{"status": "ok", "sessions": n, "max_sessions": m}'],
        ['POST /api/ear', '{"sid": id, "samples": [{"t", "ear", "pitch"}, ...]}',
         x('Current state: ready, state, p, uncertainty, warn, alarm, alarm_reason, cal_b, cal_c, cal_w, cal_status, blinks_seen, looking_down, head_pitch, learned, hist, events',
           'وضعیت جاری: ready، state، p، uncertainty، warn، alarm، alarm_reason، cal_b، cal_c، cal_w، cal_status، blinks_seen، looking_down، head_pitch، learned، hist، events')],
        ['POST /api/reset', '{"sid": id}', x('{"ok": true}: starts a new driver profile', '{"ok": true}: شروع پروفایل رانندهٔ جدید')],
    ], x('Table 7. API. The browser posts samples every 0.5 s; the server scores each request and answers with the fresh state.',
         'جدول ۷. API. مرورگر هر ۰٫۵ ثانیه نمونه‌ها را می‌فرستد و سرور هر درخواست را امتیاز می‌دهد و با وضعیت تازه پاسخ می‌دهد.'))
    d.table([x('Page', 'صفحه'), x('Purpose', 'کاربرد')], [
        [x('Overview (index.html)', 'نمای کلی (index.html)'), x('Key results on held-out drivers, method in six steps, limitations', 'نتایج اصلی روی رانندگان ناآشنا، روش در شش گام، محدودیت‌ها')],
        [x('Dataset replay (replay.html)', 'بازپخش داده (replay.html)'), x('Frame-by-frame replay of held-out drivers: eyes drawn from the EAR, probability, warnings, learned baseline, adaptation events (booklet part F)',
                                                                          'بازپخش فریم‌به‌فریم رانندگان ناآشنا: چشم‌های رسم‌شده از EAR، احتمال، هشدارها، سطح یادگرفته‌شده، رویدادهای تطبیق (بند «و» دفترچه)')],
        [x('Live test (live.html)', 'آزمون زنده (live.html)'), x('Webcam test with explained charts, learning progress, what the system learned, with/without-adaptation comparison, session recorder',
                                                                 'آزمون وب‌کم با نمودارهای توضیح‌دار، پیشرفت یادگیری، آنچه سامانه آموخته، مقایسه با/بدون تطبیق، ضبط جلسه')],
    ], x('Table 8. Pages. All pages are bilingual (Persian default, English) and work on phones.',
         'جدول ۸. صفحه‌ها. همهٔ صفحه‌ها دوزبانه‌اند (پیش‌فرض فارسی، و انگلیسی) و روی تلفن همراه کار می‌کنند.'))

    d.img(ROOT / 'report' / 'fig' / 'app_replay.png', 12, x('Figure 2. Dataset replay page at a drowsiness alarm.', 'شکل ۲. صفحهٔ بازپخش داده در لحظهٔ هشدار خواب‌آلودگی.'))
    d.img(ROOT / 'report' / 'fig' / 'app_live.png', 17, x('Figure 3. Live webcam page: alert while learning (left) and a microsleep alarm (right).',
                                                        'شکل ۳. صفحهٔ آزمون زندهٔ وب‌کم: هوشیار در حال یادگیری (چپ) و آژیر ریزخواب (راست).'))
    d.h(x('8. Installation and running', '۸. نصب و اجرا'))
    d.ul([x('pip install -r requirements.txt (and requirements-dev.txt for report and demo generation).', 'pip install -r requirements.txt (و requirements-dev.txt برای ساخت گزارش و دمو).'),
          x('Place the reference CSV at data/dms01/eye_features.csv.', 'فایل CSV مرجع را در data/dms01/eye_features.csv قرار دهید.'),
          x('python3 selftest.py: leakage, causality and safety checks.', 'python3 selftest.py: بررسی نشت، علّی بودن و ایمنی.'),
          x('python3 run_eval.py --k 3 --pair-k 3 --out results/full: full evaluation (about 22 minutes on a laptop CPU).', 'python3 run_eval.py --k 3 --pair-k 3 --out results/full: ارزیابی کامل (حدود ۲۲ دقیقه روی CPU لپ‌تاپ).'),
          x('python3 train.py --k 3: final model at models/dms01_system.pkl.', 'python3 train.py --k 3: مدل نهایی در models/dms01_system.pkl.'),
          x('python3 make_demo.py --results results/full, then python3 app_server.py and open http://localhost:8800/.', 'python3 make_demo.py --results results/full، سپس python3 app_server.py و باز کردن http://localhost:8800/.'),
          x('python3 report/build_report.py results/full and python3 docs/build_docs.py: documents (Word + PDF, both languages).', 'python3 report/build_report.py results/full و python3 docs/build_docs.py: اسناد (Word و PDF، هر دو زبان).'),
          x('python3 eval_webcam.py data/webcam/*.csv: scores recorded webcam sessions.', 'python3 eval_webcam.py data/webcam/*.csv: امتیازدهی جلسه‌های ضبط‌شدهٔ وب‌کم.')])
    d.h(x('9. Deployment', '۹. استقرار'))
    d.p(x('The Dockerfile builds a slim Python image that runs app_server.py on port 8800 with a health check. The public '
          f'prototype runs on the Liara platform ({URL}) behind HTTPS, which browsers require for camera access. A single small '
          'container serves several simultaneous live sessions, because each session costs about 0.13 s of CPU per 0.5 s update '
          'and the face model runs in the visitor\'s browser.',
          'Dockerfile یک ایمیج سبک پایتون می‌سازد که app_server.py را روی درگاه ۸۸۰۰ با بررسی سلامت اجرا می‌کند. نمونهٔ عمومی '
          f'روی پلتفرم لیارا ({URL}) پشت HTTPS اجرا می‌شود که مرورگرها برای دسترسی به دوربین الزامی می‌دانند. یک کانتینر کوچک '
          'چند جلسهٔ زندهٔ هم‌زمان را پوشش می‌دهد، زیرا هر جلسه حدود ۰٫۱۳ ثانیه CPU در هر به‌روزرسانی ۰٫۵ ثانیه‌ای مصرف می‌کند و '
          'مدل چهره در مرورگر بازدیدکننده اجرا می‌شود.'))
    d.h(x('10. In-vehicle installation and integration', '۱۰. نصب و یکپارچه‌سازی در خودرو'))
    d.p(x('The algorithm needs only eye measurements per frame, so the same software runs in two product forms: integrated by the '
          'carmaker, or as a retrofit kit for fleets. The hardware and wiring below are the reference design for both.',
          'الگوریتم فقط به اندازه‌گیری چشم در هر فریم نیاز دارد؛ پس همین نرم‌افزار در دو شکل محصول اجرا می‌شود: یکپارچه‌شده توسط '
          'خودروساز، یا کیت نصب پس از فروش برای ناوگان. سخت‌افزار و اتصالات زیر طرح مرجع هر دو است.'))
    d.table([x('Item', 'مورد'), x('Reference design', 'طرح مرجع')], [
        [x('Camera position', 'جای دوربین'),
         x('On the steering column or the dashboard directly behind the wheel, 40–70 cm from the face, slightly below eye level and '
           'looking up at the face; not blocked by the wheel rim or hands. An A-pillar mount is an alternative when the column is not available.',
           'روی ستون فرمان یا داشبورد درست پشت فرمان، ۴۰ تا ۷۰ سانتی‌متر از صورت، کمی پایین‌تر از سطح چشم و رو به بالا به سمت صورت؛ '
           'بدون پوشیده شدن با حلقهٔ فرمان یا دست‌ها. نصب روی ستون A جایگزینی است وقتی ستون فرمان در دسترس نباشد.')],
        [x('Camera type', 'نوع دوربین'),
         x('Near-infrared (940 nm) global-shutter camera with its own IR illumination, 30 fps: works at night, in tunnels and through most '
           'sunglasses, and is not affected by cabin lighting.',
           'دوربین مادون قرمز نزدیک (۹۴۰ نانومتر) با شاتر سراسری و نوردهی IR خودش، ۳۰ فریم بر ثانیه: در شب، تونل و با بیشتر عینک‌های '
           'آفتابی کار می‌کند و از نور داخل کابین اثر نمی‌پذیرد.')],
        [x('Compute: carmaker version', 'پردازش: نسخهٔ خودروساز'),
         x('Runs on an existing processor (driver-monitoring, driver-assistance or infotainment unit). The decision core needs about 0.15 ms '
           'of CPU per frame and a few kilobytes of state per driver; the boosted trees can be compiled to plain C.',
           'روی پردازندهٔ موجود اجرا می‌شود (واحد پایش راننده، دستیار راننده یا سامانهٔ سرگرمی). هستهٔ تصمیم حدود ۰٫۱۵ میلی‌ثانیه CPU '
           'برای هر فریم و چند کیلوبایت وضعیت برای هر راننده نیاز دارد؛ درخت‌های تقویت‌شده به C ساده کامپایل می‌شوند.')],
        [x('Compute: retrofit kit', 'پردازش: کیت نصب'),
         x('A small ARM computer behind the dashboard, powered from the 12 V ignition line through a regulator, starting with the engine.',
           'یک رایانهٔ کوچک ARM پشت داشبورد که از خط ۱۲ ولت سوئیچ و از طریق رگولاتور تغذیه می‌شود و با روشن شدن خودرو راه می‌افتد.')],
        [x('Camera link', 'اتصال دوربین'), x('MIPI-CSI (integrated) or USB (retrofit).', 'MIPI-CSI (یکپارچه) یا USB (کیت نصب).')],
        [x('Vehicle bus (CAN)', 'گذرگاه خودرو (CAN)'),
         x('Speed: warnings only above a minimum speed (for example 20 km/h, as in EU rules). Ignition, door and seat events: a new driver '
           'starts a new profile (the driver change that the eye signal alone cannot detect).',
           'سرعت: هشدار فقط بالاتر از سرعت کمینه (مثلاً ۲۰ کیلومتر بر ساعت، مانند مقررات اروپا). رویدادهای سوئیچ، در و صندلی: رانندهٔ '
           'جدید پروفایل جدید آغاز می‌کند (تعویض راننده‌ای که سیگنال چشم به‌تنهایی تشخیص نمی‌دهد).')],
        [x('Alert outputs', 'خروجی هشدار'),
         x('CHECK DRIVER as an icon or message in the instrument cluster; DROWSINESS ALARM as a chime or buzzer, escalating to seat or '
           'steering-wheel vibration if it persists; LOOKING DOWN as a separate eyes-on-road message.',
           '«بررسی راننده» به‌صورت نماد یا پیام در صفحهٔ آمپر؛ «هشدار خواب‌آلودگی» به‌صورت زنگ یا بوق که در صورت ادامه به لرزش صندلی '
           'یا فرمان تشدید می‌شود؛ «نگاه به پایین» به‌صورت پیام جداگانهٔ «چشم به جاده».')],
        [x('Data and privacy', 'داده و حریم خصوصی'),
         x('All processing on board; no images stored or sent. Optionally, anonymised event counts (alarms per hour) to a fleet dashboard, '
           'with driver consent.',
           'همهٔ پردازش درون خودرو؛ هیچ تصویری ذخیره یا ارسال نمی‌شود. به‌صورت اختیاری، شمار ناشناس رویدادها (آژیر در ساعت) به داشبورد '
           'ناوگان، با رضایت راننده.')],
    ], x('Table 9. Reference installation.', 'جدول ۹. نصب مرجع.'))
    d.p(x('Fitting a retrofit kit takes four steps: (1) mount the camera on the column or dashboard and aim it at the driver\'s face; (2) '
          'mount the computer and connect it to the 12 V ignition line; (3) connect the CAN interface (speed, ignition, doors) and the '
          'buzzer or display; (4) power on and check that the face is detected. There is no per-driver calibration step: the system '
          'learns each driver during the first one to two minutes of driving, with its safety alarms active from the first frame.',
          'نصب کیت در چهار گام انجام می‌شود: (۱) دوربین را روی ستون فرمان یا داشبورد نصب و به سمت صورت راننده تنظیم کنید؛ (۲) رایانه '
          'را نصب و به خط ۱۲ ولت سوئیچ وصل کنید؛ (۳) رابط CAN (سرعت، سوئیچ، درها) و بوق یا نمایشگر را وصل کنید؛ (۴) دستگاه را روشن '
          'کنید و بررسی کنید که چهره تشخیص داده می‌شود. هیچ مرحلهٔ کالیبراسیون برای هر راننده وجود ندارد: سامانه هر راننده را در یکی '
          'دو دقیقهٔ نخست رانندگی یاد می‌گیرد و آژیرهای ایمنی‌اش از نخستین فریم فعال‌اند.'))
    d.h(x('11. Recording and scoring webcam sessions', '۱۱. ضبط و امتیازدهی جلسه‌های وب‌کم'))
    d.p(x('The live page records the per-frame EAR, head pitch, the user\'s label and the system outputs as a CSV (no images). '
          'Protocol used for the real-world benchmark:',
          'صفحهٔ زنده EAR هر فریم، زاویهٔ سر، برچسب کاربر و خروجی‌های سامانه را به‌صورت CSV ضبط می‌کند (بدون تصویر). '
          'پروتکل سنجش در دنیای واقعی:'))
    d.ul([x('Normal use, 10–15 minutes, never labelled drowsy: reading, typing, talking, looking at a phone, looking around.',
            'استفادهٔ عادی ۱۰ تا ۱۵ دقیقه بدون برچسب خواب‌آلودگی: خواندن، تایپ، صحبت، نگاه به گوشی، نگاه به اطراف.'),
          x('Acted drowsiness, about 8 minutes: 2 minutes normal, then about five 20–40 s episodes (slow heavy blinks, eyes '
            'drifting half-closed, 2–3 s closures, nodding), pressing "acting drowsy" at the start and "alert again" at the end.',
            'خواب‌آلودگی نمایشی حدود ۸ دقیقه: ۲ دقیقه عادی، سپس حدود پنج دورهٔ ۲۰ تا ۴۰ ثانیه‌ای (پلک‌زدن کند و سنگین، نیمه‌بسته '
            'شدن چشم، بستن ۲ تا ۳ ثانیه‌ای، چرت سر)، با زدن دکمهٔ «خودم را خواب‌آلود نشان می‌دهم» در شروع و «دوباره هوشیارم» در پایان.'),
          x('Variations: dim light, glasses, another person.', 'تنوع شرایط: نور کم، عینک، فرد دیگر.'),
          x('Score with eval_webcam.py: warning episodes per alert hour, share of alert time warned (levels 1 and 2), detection '
            'rate and delay of acted episodes, looking-down share; with adaptation on and off.',
            'امتیازدهی با eval_webcam.py: تعداد هشدار در هر ساعت هوشیاری، سهم زمان هوشیاری همراه با هشدار (سطح ۱ و ۲)، نرخ و تأخیر '
            'تشخیص دوره‌های نمایشی، سهم نگاه به پایین؛ با تطبیق روشن و خاموش.')])
    d.h(x('12. Quality assurance', '۱۲. تضمین کیفیت'))
    d.ul([x('selftest.py checks that forbidden columns (driver ID, label, file tag, scenario) never reach the models, that outputs '
            'are causal (a prefix run equals the full run up to that point), that maximal uncertainty never suppresses an alarm, '
            'that calibration parameters stay in range and adaptation-off equals the population prior, and the CPU time per frame.',
            'selftest.py بررسی می‌کند که ستون‌های ممنوع (شناسهٔ راننده، برچسب، برچسب نام فایل، سناریو) هرگز به مدل نرسند، خروجی‌ها '
            'علّی باشند (اجرای یک پیشوند با اجرای کامل تا همان نقطه برابر است)، بیشینهٔ عدم قطعیت هیچ آژیری را سرکوب نکند، '
            'پارامترهای کالیبراسیون در محدوده بمانند و حالت تطبیق خاموش با پیشین جمعیتی برابر باشد؛ زمان CPU هر فریم هم سنجیده می‌شود.'),
          x('The live server was checked against the offline pipeline: incremental and batch results are identical.',
            'سرور زنده با خط لولهٔ آفلاین مقایسه شد: نتایج افزایشی و یکجا یکسان‌اند.'),
          x('All splits are by driver; every threshold and calibration is fitted on training drivers only (inner out-of-fold).',
            'همهٔ تقسیم‌ها بر اساس راننده است؛ هر آستانه و کالیبراسیون فقط روی رانندگان آموزشی برازش می‌شود (خارج از فولد درونی).'),
          x('Fixed seeds; the evaluation writes all metrics to CSV for re-checking.', 'بذرهای تصادفی ثابت؛ همهٔ معیارها برای بازبینی در CSV ذخیره می‌شوند.')])
    d.h(x('13. Privacy and safety notes', '۱۳. حریم خصوصی و ایمنی'))
    d.ul([x('Only numbers leave the browser; nothing is stored on the server beyond the in-memory session.',
            'فقط اعداد از مرورگر خارج می‌شوند؛ جز جلسهٔ درون حافظه چیزی روی سرور ذخیره نمی‌شود.'),
          x('Research prototype: it is not a certified safety system and must not be used to drive a real vehicle.',
            'نمونهٔ پژوهشی است: سامانهٔ ایمنی گواهی‌شده نیست و نباید در رانندگی واقعی به آن تکیه کرد.'),
          x('In a vehicle, the same algorithm would run on-board with a near-infrared camera (see the technical report).',
            'در خودرو همین الگوریتم روی سخت‌افزار خودرو با دوربین مادون قرمز نزدیک اجرا می‌شود (گزارش فنی را ببینید).')])
    return d


# ============================================================================ research paper
def paper(lang):
    x = lambda en, fa: fa if lang == 'fa' else en
    d = Doc(lang)
    d.title(x('Safe label-free self-calibration for eye-based driver drowsiness detection on unseen drivers',
              'خودکالیبراسیون ایمن و بدون برچسب برای تشخیص خواب‌آلودگی راننده از روی چشم، روی رانندگان ناآشنا'))
    d.sub(x(f'{TEAM["en"]} · Kerman Motor problem-driven AI competition, challenge DMS-01 · Azar 1405',
            f'{TEAM["fa"]} · رقابت مسئله‌محور هوش مصنوعی کرمان‌موتور، چالش DMS-01 · آذر ۱۴۰۵'))
    d.abstract(x(
        'Eye-aspect-ratio (EAR) drowsiness detectors degrade on new drivers because eye geometry, glasses and camera '
        'placement shift the signal more than drowsiness does. Adapting to each driver online is the obvious remedy, but '
        'without labels it is unsafe: a system that learns while the driver is drowsy can learn drowsiness as normal. We '
        'present a self-calibrating detector that estimates a driver\'s open- and closed-eye levels from unlabelled EAR with '
        'whole-history quantiles and blink bottoms, feeds calibrated features to a frozen gradient-boosted ensemble, and '
        'surrounds the adaptation with independent guards: a frozen anchor model, rollback, a profile bank and a '
        'never-suppress uncertainty policy. On the NTHU-DDD eye-feature data, evaluated strictly leave-one-driver-out over 12 '
        f'test scenarios, the system reaches AUROC {f(K["auc_a"])} on unseen drivers against {f(K["auc_s"])} for an otherwise '
        f'identical model on raw features and 0.626 reported for this data, raises the worst-driver AUROC from {f(K["worst_s"])} '
        f'to {f(K["worst_a"])}, and runs at about {us_frame:.0f} µs per frame on a CPU. During prolonged drowsiness the adaptive '
        f'system\'s recall does not decline. A live webcam study shows where benchmark-trained detectors fail on real faces, '
        'and motivates a head-pose quality gate that separates looking down from eye closure.',
        'آشکارسازهای خواب‌آلودگی مبتنی بر نسبت ابعاد چشم (EAR) روی رانندگان جدید افت می‌کنند، زیرا هندسهٔ چشم، عینک و جای '
        'دوربین سیگنال را بیش از خود خواب‌آلودگی جابه‌جا می‌کنند. تطبیق برخط با هر راننده راه‌حل روشن است، اما بدون برچسب '
        'ناایمن است: سامانه‌ای که هنگام خواب‌آلودگی راننده یاد می‌گیرد، ممکن است خواب‌آلودگی را «عادی» بیاموزد. ما آشکارسازی '
        'خودکالیبره ارائه می‌کنیم که سطح چشم باز و بستهٔ راننده را از EAR بدون برچسب، با چندک‌های کل تاریخچه و کف پلک‌زدن‌ها '
        'تخمین می‌زند، ویژگی‌های کالیبره را به مجموعه‌ای منجمد از درخت‌های تقویت‌شده می‌دهد و تطبیق را با محافظ‌های مستقل '
        'احاطه می‌کند: مدل لنگر منجمد، بازگردانی، بانک پروفایل و سیاست عدم سرکوب هشدار به‌خاطر عدم قطعیت. روی دادهٔ ویژگی‌های '
        'چشم NTHU-DDD، با ارزیابی سخت‌گیرانهٔ کنار گذاشتن هر راننده در ۱۲ سناریوی آزمون، سامانه روی رانندگان ناآشنا به AUROC '
        f'{f(K["auc_a"])} می‌رسد، در برابر {f(K["auc_s"])} برای مدلی یکسان روی ویژگی‌های خام و 0.626 گزارش‌شده برای همین داده؛ '
        f'AUROC بدترین راننده را از {f(K["worst_s"])} به {f(K["worst_a"])} می‌رساند و حدود {us_frame:.0f} میکروثانیه برای هر فریم '
        f'روی CPU زمان می‌برد. در خواب‌آلودگی طولانی نرخ تشخیص سامانهٔ تطبیقی کاهش نمی‌یابد. یک مطالعهٔ زنده با '
        'وب‌کم نشان می‌دهد آشکارسازهای آموزش‌دیده روی دادهٔ مرجع کجا روی چهرهٔ واقعی شکست می‌خورند و انگیزهٔ یک دروازهٔ کیفیت '
        'وضعیت سر را فراهم می‌کند که نگاه به پایین را از بسته شدن چشم جدا می‌کند.'))
    d.kw(x('driver monitoring, drowsiness detection, eye aspect ratio, test-time adaptation, self-calibration, uncertainty',
           'پایش راننده، تشخیص خواب‌آلودگی، نسبت ابعاد چشم، تطبیق در زمان آزمون، خودکالیبراسیون، عدم قطعیت'))

    d.h(x('1. Introduction', '۱. مقدمه'))
    d.p(x('Driver fatigue contributes to a large share of serious crashes, and regulation now requires drowsiness and '
          'distraction warnings in new vehicles in the European Union. Camera-based systems usually measure eyelid aperture, '
          'often through the eye aspect ratio (EAR) of Soukupová and Čech [2]. A fixed EAR threshold, however, does not transfer '
          'between people: on the reference data the median EAR differs by about 40% between drivers, and a fixed threshold '
          'reaches only AUROC 0.62 on unseen drivers.',
          'خستگی راننده در بخش بزرگی از تصادف‌های جدی نقش دارد و مقررات اتحادیهٔ اروپا اکنون هشدار خواب‌آلودگی و حواس‌پرتی را در '
          'خودروهای نو الزامی کرده است. سامانه‌های مبتنی بر دوربین معمولاً گشودگی پلک را اندازه می‌گیرند، اغلب با نسبت ابعاد چشم '
          '(EAR) سوکوپووا و چخ [2]. اما آستانهٔ ثابت EAR بین افراد منتقل نمی‌شود: در دادهٔ مرجع میانهٔ EAR بین رانندگان حدود ۴۰٪ '
          'تفاوت دارد و آستانهٔ ثابت روی رانندگان ناآشنا فقط به AUROC 0.62 می‌رسد.'))
    d.p(x('Personalising the detector online is attractive but hazardous. Test-time adaptation methods can collapse under long '
          'non-stationary streams [4], and a drowsiness detector that adapts during a drowsy episode erodes exactly the contrast '
          'it needs. The challenge therefore asks for adaptation that is label-free, needs no manual calibration, does not assume '
          'the driver starts alert, and can be shown to be safe.',
          'شخصی‌سازی برخط آشکارساز جذاب ولی پرخطر است. روش‌های تطبیق در زمان آزمون در جریان‌های طولانی و ناایستا ممکن است '
          'فروبپاشند [4] و آشکارسازی که در یک دورهٔ خواب‌آلودگی تطبیق می‌یابد، دقیقاً همان تمایزی را که لازم دارد از بین می‌برد. '
          'از این رو چالش، تطبیقی می‌خواهد که بدون برچسب باشد، به کالیبراسیون دستی نیاز نداشته باشد، فرض نکند راننده هوشیار شروع '
          'می‌کند و ایمنی‌اش قابل نشان دادن باشد.'))
    d.p(x('Our contributions are: (i) a self-calibration scheme whose estimates are robust to drowsy starts by construction; '
          '(ii) a safety architecture in which adaptation can never lower the warning floor; (iii) a strict leave-one-driver-out '
          'evaluation with 12 scenarios, including unsafe-adaptation and forgetting measures; and (iv) a live validation that '
          'exposes failure modes invisible in the benchmark, with a head-pose quality gate as a remedy.',
          'دستاوردهای ما: (۱) طرح خودکالیبراسیونی که برآوردهایش به‌طور ساختاری در برابر شروع خواب‌آلود مقاوم است؛ (۲) معماری '
          'ایمنی‌ای که در آن تطبیق هرگز کف هشدار را پایین نمی‌آورد؛ (۳) ارزیابی سخت‌گیرانه با کنار گذاشتن هر راننده در ۱۲ سناریو، '
          'شامل سنجش تطبیق ناایمن و فراموشی؛ و (۴) اعتبارسنجی زنده‌ای که حالت‌های شکست نامرئی در دادهٔ مرجع را آشکار می‌کند، '
          'همراه با دروازهٔ کیفیت وضعیت سر به‌عنوان راه‌حل.'))

    d.h(x('2. Related work', '۲. پیشینهٔ پژوهش'))
    d.p(x('Eye-based drowsiness detection ranges from PERCLOS-style rules to deep temporal models on video [3]. On the same '
          'eye-feature release of NTHU-DDD, a subject-independent temporal framework reports AUROC 0.626 [1]. Test-time '
          'adaptation adjusts models to a shifted target without labels, but continual variants are known to drift and '
          'collapse; simple resets are competitive [4]. Conformal prediction offers distribution-free uncertainty that can be '
          'adapted under shift [5]. We combine a deliberately simple, slow adaptation of the input representation with frozen '
          'models and conformal uncertainty, rather than adapting model weights.',
          'تشخیص خواب‌آلودگی از روی چشم از قواعد سبک PERCLOS تا مدل‌های زمانی عمیق روی ویدئو را در بر می‌گیرد [3]. روی همین '
          'نسخهٔ ویژگی‌های چشم NTHU-DDD، یک چارچوب زمانی مستقل از فرد AUROC 0.626 گزارش کرده است [1]. تطبیق در زمان آزمون مدل را '
          'بدون برچسب با دامنهٔ جابه‌جاشده هماهنگ می‌کند، اما نسخه‌های پیوسته‌اش دچار رانش و فروپاشی می‌شوند و بازنشانی ساده رقیب '
          'جدی آن‌هاست [4]. پیش‌بینی همدیس عدم قطعیت مستقل از توزیع ارائه می‌دهد که تحت جابه‌جایی هم قابل تطبیق است [5]. ما به '
          'جای تطبیق وزن‌های مدل، تطبیقی عمداً ساده و کند در بازنمایی ورودی را با مدل‌های منجمد و عدم قطعیت همدیس ترکیب می‌کنیم.'))

    d.h(x('3. Method', '۳. روش'))
    d.img(ROOT / 'report' / 'arch.png', 8, x('Fig. 1. Per-frame data flow: frozen anchor (teal), self-adapting path (purple), safety links (dashed).',
                                             'شکل ۱. جریان داده در هر فریم: لنگر منجمد (سبزآبی)، مسیر خودتطبیق (بنفش)، پیوندهای ایمنی (خط‌چین).'))
    d.h(x('3.1 Signal and features', '۳-۱ سیگنال و ویژگی‌ها'), 2)
    d.p(x('EAR frames at 30 fps are checked for validity, held over gaps and given a causal quality score. Causal multi-scale '
          'features (0.5–60 s) describe levels, slopes, closures, blink rate and duration, and PERCLOS at several thresholds.',
          'فریم‌های EAR با نرخ ۳۰ فریم بر ثانیه از نظر اعتبار بررسی، در شکاف‌ها نگه داشته و با امتیاز کیفیت علّی همراه می‌شوند. '
          'ویژگی‌های علّی چندمقیاسی (۰٫۵ تا ۶۰ ثانیه) سطح، شیب، بسته‌شدن‌ها، نرخ و مدت پلک‌زدن و PERCLOS در چند آستانه را توصیف می‌کنند.'))
    d.h(x('3.2 Self-calibration', '۳-۲ خودکالیبراسیون'), 2)
    d.p(x('A histogram of the driver\'s valid EAR over the session gives the open-eye level b as its 90th percentile; the closed '
          'level c is the median bottom of detected blinks; the driver\'s natural blink rate is learned the same way. All are shrunk '
          'toward population priors during warm-up, and the confidence w = n/(n0+n) grows with data. Because even drowsy drivers open their eyes fully between closures, an upper '
          'quantile of the whole history is a valid open-level estimate whatever state the session starts in, and it moves only '
          'slowly during a drowsy episode. The adaptive model receives EAR/b, the openness (EAR−c)/(b−c) and their temporal '
          'features alongside raw features; rescaled training copies teach it to rely on them.',
          'هیستوگرام EAR معتبر راننده در طول جلسه، سطح چشم باز b را به‌صورت صدک ۹۰ آن می‌دهد؛ سطح بسته c میانهٔ کف پلک‌زدن‌های '
          'تشخیص‌داده‌شده است و نرخ طبیعی پلک‌زدن راننده هم به همین روش آموخته می‌شود. همه در دورهٔ گرم شدن به سمت پیشین جمعیتی کشیده می‌شوند و اطمینان w = n/(n0+n) با افزایش داده '
          'رشد می‌کند. چون حتی رانندهٔ خواب‌آلود بین بسته‌شدن‌ها چشمش را کامل باز می‌کند، چندک بالای کل تاریخچه برآورد معتبری از سطح '
          'باز است، فارغ از اینکه جلسه در چه وضعیتی شروع شود، و در دورهٔ خواب‌آلودگی فقط به‌کندی جابه‌جا می‌شود. مدل تطبیقی EAR/b، '
          'گشودگی (EAR−c)/(b−c) و ویژگی‌های زمانی آن‌ها را در کنار ویژگی‌های خام دریافت می‌کند؛ نسخه‌های مقیاس‌شدهٔ داده در آموزش، '
          'تکیه بر این ویژگی‌ها را به مدل می‌آموزند.'))
    d.h(x('3.3 Safety architecture', '۳-۳ معماری ایمنی'), 2)
    d.ul([x('Frozen models: no model weight changes after training; only the input profile adapts.',
            'مدل‌های منجمد: پس از آموزش هیچ وزنی تغییر نمی‌کند؛ فقط پروفایل ورودی تطبیق می‌یابد.'),
          x('Static anchor: a model on raw features provides a safety floor (it can raise the alarm alone) and judges rollback: '
            'if it alarms confidently while the open level sinks, the profile is restored and learning frozen.',
            'لنگر ثابت: مدلی روی ویژگی‌های خام کف ایمنی فراهم می‌کند (به‌تنهایی می‌تواند آژیر بدهد) و دربارهٔ بازگردانی داوری می‌کند: '
            'اگر با اطمینان هشدار دهد در حالی که سطح باز پایین می‌رود، پروفایل بازگردانده و یادگیری متوقف می‌شود.'),
          x('Profile bank and soft reset: a suspected driver change keeps 15% of the old history, so a false detection is cheap; '
            'a returning driver\'s profile is restored.',
            'بانک پروفایل و بازنشانی نرم: در صورت گمان تعویض راننده ۱۵٪ تاریخچهٔ قبلی حفظ می‌شود تا تشخیص اشتباه کم‌هزینه باشد؛ '
            'پروفایل رانندهٔ بازگشته بازیابی می‌شود.'),
          x('Never suppress: uncertainty is computed after the warning decision and can only escalate.',
            'عدم سرکوب: عدم قطعیت پس از تصمیم هشدار محاسبه می‌شود و فقط می‌تواند آن را تشدید کند.')])
    d.h(x('3.4 Decision', '۳-۴ تصمیم‌گیری'), 2)
    d.p(x('Probabilities from bootstrap LightGBM ensembles [6] are Platt-calibrated on out-of-fold predictions of the training '
          'drivers. Level 1 (CHECK DRIVER) fires when the smoothed probability exceeds a threshold set by a false-alarm budget on the '
          'training drivers (warning on at most 30% of their alert frames). '
          'Level 2 (ALARM) requires level-1 risk plus visible eye evidence relative to the driver\'s own open level, or a '
          'microsleep (1.5 s) or sustained narrowing (5 s). A Mondrian conformal set at α = 0.1 and the data quality define the '
          'uncertain state.',
          'احتمال‌های مجموعه‌های بوت‌استرپ LightGBM [6] با روش Platt روی پیش‌بینی‌های خارج از فولد رانندگان آموزشی کالیبره '
          'می‌شوند. سطح ۱ (بررسی راننده) وقتی فعال می‌شود که احتمال هموارشده از آستانه‌ای بگذرد که با بودجهٔ هشدار کاذب روی رانندگان '
          'آموزشی تعیین شده است (هشدار روی حداکثر ۳۰٪ فریم‌های هوشیار آن‌ها). سطح ۲ '
          '(آژیر) به ریسک سطح ۱ به‌علاوهٔ شواهد چشمی آشکار نسبت به سطح باز خود راننده، یا ریزخواب (۱٫۵ ثانیه) یا تنگ‌ماندن پایدار '
          '(۵ ثانیه) نیاز دارد. مجموعهٔ همدیس موندریان با α = 0.1 و کیفیت داده وضعیت نامطمئن را تعیین می‌کنند.'))

    d.h(x('4. Experimental protocol', '۴. پروتکل آزمایش'))
    d.p(x('Data: 65,929 EAR frames from 4 drivers and 27 clips of NTHU-DDD. Leave-one-driver-out with inner out-of-fold fitting '
          'for every threshold; held-out clips form continuous sessions in random order. Scenarios: new driver (D01), drowsy '
          'start (D02), drift and eye size (D03), long drowsiness (D04), driver switch and return (D05, D06, leave-two-out), '
          'noise (D07), missing data (D08), limited training data (D09), combined (D10), adaptation off (D11) and high '
          'uncertainty (D12). Metrics are computed per driver and averaged; worst-driver results are reported.',
          'داده: ۶۵٬۹۲۹ فریم EAR از ۴ راننده و ۲۷ کلیپ NTHU-DDD. کنار گذاشتن هر راننده، با برازش درونی خارج از فولد برای هر '
          'آستانه؛ کلیپ‌های رانندهٔ کنارگذاشته به ترتیب تصادفی جلسه‌های پیوسته می‌سازند. سناریوها: رانندهٔ جدید (D01)، شروع '
          'خواب‌آلود (D02)، رانش و اندازهٔ چشم (D03)، خواب‌آلودگی طولانی (D04)، تعویض و بازگشت راننده (D05 و D06، کنار گذاشتن دو '
          'راننده)، نویز (D07)، دادهٔ گمشده (D08)، دادهٔ آموزشی محدود (D09)، ترکیبی (D10)، تطبیق خاموش (D11) و عدم قطعیت بالا '
          '(D12). معیارها برای هر راننده محاسبه و میانگین گرفته می‌شوند و نتیجهٔ بدترین راننده گزارش می‌شود.'))

    d.h(x('5. Results', '۵. نتایج'))
    d.table([x('System (D01)', 'سامانه (D01)'), 'AUROC', x('Worst', 'بدترین'), x('Recall', 'نرخ تشخیص'), x('FAR', 'هشدار کاذب'), 'Macro-F1'], [
        [x('Adaptive (ours)', 'تطبیقی (روش ما)'), f(K['auc_a']), f(K['worst_a']), f(K['rec_a']), f(K['far_a']), f(K['f1_a'])],
        [x('Adaptation off', 'تطبیق خاموش'), f(K['auc_o']), f(worst(D, 'adapt_off', 'auroc')), f(mean(D, 'adapt_off', 'recall')), f(mean(D, 'adapt_off', 'far')), f(mean(D, 'adapt_off', 'macro_f1'))],
        [x('Static anchor', 'لنگر ثابت'), f(K['auc_s']), f(K['worst_s']), f(mean(D, 'static', 'recall')), f(K['far_s']), f(K['f1_s'])],
        [x('Best simple baseline', 'بهترین روش پایهٔ ساده'), f(best_base), '–', '–', '–', '–'],
        [x('Published [1]', 'نتیجهٔ منتشرشده [1]'), '0.626', '0.540', '0.701', '≈0.55', '–'],
    ], x('Table 1. Unseen drivers (mean of 4 folds). Recall, FAR and F1 use the level-1 warning.',
         'جدول ۱. رانندگان ناآشنا (میانگین ۴ فولد). نرخ تشخیص، هشدار کاذب و F1 بر اساس هشدار سطح ۱.'))
    d.p(x(f'Self-calibration helps most where it was designed to: with 0.75× eye geometry AUROC is {f(K["e75_a"])} against '
          f'{f(K["e75_s"])} static and {f(K["e75_o"])} with adaptation off; under heavy noise {f(K["n04_a"])} vs {f(K["n04_s"])}; '
          f'during long drowsiness {f(K["lng_a"])} vs {f(K["lng_s"])}. The level-2 alarm has false-alarm rate {f(K["afar_a"])} at '
          f'precision {f(K["aprec_a"])}.',
          f'خودکالیبراسیون بیشترین کمک را همان جایی می‌کند که برایش طراحی شده: با هندسهٔ چشم 0.75 برابر، AUROC برابر {f(K["e75_a"])} '
          f'است در برابر {f(K["e75_s"])} برای مدل ثابت و {f(K["e75_o"])} با تطبیق خاموش؛ در نویز شدید {f(K["n04_a"])} در برابر '
          f'{f(K["n04_s"])}؛ در خواب‌آلودگی طولانی {f(K["lng_a"])} در برابر {f(K["lng_s"])}. آژیر سطح ۲ نرخ هشدار کاذب {f(K["afar_a"])} '
          f'با دقت {f(K["aprec_a"])} دارد.'))
    d.img(FIG / 'scen_auroc.png', 8.3, x('Fig. 2. AUROC per scenario for the three systems.', 'شکل ۲. AUROC هر سناریو برای سه سامانه.'))
    d.p(x(f'Safety. Under a long drowsy exposure (D04) the adaptive system\'s recall does not decline ({f(u.loc["adaptive","recall_first"])} '
          f'in the first third, {f(u.loc["adaptive","recall_last"])} in the last); at the end it is {unsafe_loss:.3f} below the same '
          f'model with adaptation off, a gap already present at the start of the exposure. No warning was '
          f'suppressed by the uncertainty logic in any scenario. ' + (f'The forgetting measure on a returning driver is {fg:.3f} AUROC. ' if fg is not None else '') +
          f'Inference costs about {us_frame:.0f} µs per frame' + (f', of which the calibrator update is {AT["adaptation_us_per_frame"]:.0f} µs.' if AT else '.'),
          f'ایمنی. در مواجههٔ طولانی با خواب‌آلودگی (D04) نرخ تشخیص سامانهٔ تطبیقی کاهش نمی‌یابد ({f(u.loc["adaptive","recall_first"])} در '
          f'یک‌سوم نخست و {f(u.loc["adaptive","recall_last"])} در یک‌سوم پایانی)؛ در پایان {unsafe_loss:.3f} کمتر از همان مدل با تطبیق خاموش '
          f'است، اختلافی که از آغاز مواجهه وجود دارد. در هیچ سناریویی '
          f'هشداری به‌خاطر عدم قطعیت سرکوب نشد. ' + (f'معیار فراموشی روی رانندهٔ بازگشته {fg:.3f} AUROC است. ' if fg is not None else '') +
          f'استنتاج حدود {us_frame:.0f} میکروثانیه در هر فریم زمان می‌برد' + (f' که {AT["adaptation_us_per_frame"]:.0f} میکروثانیهٔ آن به‌روزرسانی کالیبراتور است.' if AT else '.')))
    d.p(x(f'Weaknesses. Sessions that start drowsy remain hard (D02: {f(K["d02_a"])} vs {f(K["d02_s"])} static), and with 50% of '
          f'frames missing the static model is better ({f(K["m50_s"])} vs {f(K["m50_a"])}).',
          f'نقاط ضعف. جلسه‌هایی که خواب‌آلود شروع می‌شوند دشوار می‌مانند (D02: {f(K["d02_a"])} در برابر {f(K["d02_s"])} مدل ثابت) '
          f'و با حذف ۵۰٪ فریم‌ها مدل ثابت بهتر است ({f(K["m50_s"])} در برابر {f(K["m50_a"])}).'))

    d.h(x('6. Live validation', '۶. اعتبارسنجی زنده'))
    d.p(x('A browser prototype computes EAR with the same landmark definition as the dataset and runs the system incrementally '
          '(identical to the offline pipeline). Scripted webcam sessions of a real user (normal driving, mirror checks, talking, phone '
          'use, rapid blinking, microsleeps, heavy eyelids, nods) exposed failure modes that the benchmark cannot show: (a) deep but '
          'normal webcam blinks counted as eye-closure evidence; (b) an uncertainty rule turned frames of an alert face into warnings, '
          'because an alert face sits at a risk of about 0.55–0.6; (c) a macro-F1 operating point fitted on 55%-drowsy data put that face '
          'above the threshold; (d) fully closed eyes read EAR ≈ 0, were flagged invalid and broke the microsleep count; (e) looking down '
          'at a phone lowers the eyelids and reads as half-closed eyes, and an EAR-only driver-change detector mistook it for a new '
          'driver. The fixes are decision rules only (models unchanged): long-closure evidence, uncertainty as its own state, a '
          'false-alarm budget (threshold 0.55 → 0.63), a microsleep count that accepts EAR ≈ 0 and short jitter, and a head-pose quality '
          'gate that skips frames with the head tilted down by more than 12° and reports a separate looking-down warning, while a head '
          'drop with the eyes already closed still counts as a drowsy nod.',
          'یک نمونهٔ مرورگری EAR را با همان تعریف نقاط دادهٔ مرجع محاسبه می‌کند و سامانه را به‌صورت افزایشی (یکسان با خط لولهٔ آفلاین) '
          'اجرا می‌کند. جلسه‌های برنامه‌ریزی‌شدهٔ وب‌کم یک کاربر واقعی (رانندگی عادی، نگاه به آینه، صحبت، استفاده از گوشی، پلک‌زدن '
          'سریع، ریزخواب، پلک سنگین، چرت سر) حالت‌های شکستی را آشکار کردند که دادهٔ مرجع نمی‌تواند نشان دهد: (الف) پلک‌زدن عمیق ولی '
          'عادی در وب‌کم شاهد بسته شدن چشم شمرده می‌شد؛ (ب) قاعده‌ای در عدم قطعیت فریم‌های چهرهٔ هوشیار را به هشدار تبدیل می‌کرد، چون '
          'ریسک چهرهٔ هوشیار حدود 0.55 تا 0.6 است؛ (پ) نقطهٔ کار Macro-F1 که روی داده‌ای با ۵۵٪ خواب‌آلودگی برازش شده بود، این چهره را '
          'بالای آستانه می‌گذاشت؛ (ت) چشم کاملاً بسته EAR نزدیک صفر دارد، نامعتبر علامت می‌خورد و شمارش ریزخواب را قطع می‌کرد؛ (ث) نگاه '
          'به گوشی پلک را پایین می‌آورد و چشم نیمه‌بسته خوانده می‌شود، و آشکارساز تعویض راننده آن را رانندهٔ جدید می‌پنداشت. اصلاح‌ها '
          'فقط در قواعد تصمیم‌اند (مدل‌ها تغییر نکرده‌اند): شواهد بسته‌شدن طولانی، عدم قطعیت به‌عنوان وضعیت جداگانه، بودجهٔ هشدار کاذب '
          '(آستانه از 0.55 به 0.63)، شمارش ریزخواب که EAR نزدیک صفر و لرزش کوتاه را می‌پذیرد، و دروازهٔ کیفیت وضعیت سر که فریم‌های با '
          'شیب سر بیش از ۱۲ درجه را کنار می‌گذارد و هشدار جداگانهٔ نگاه به پایین می‌دهد، در حالی که افتادن سر با چشم از پیش بسته '
          'همچنان چرت خواب‌آلودگی است.'))
    if WEB is not None:
        al = WEB.alert_min.sum()
        l1 = (WEB.L1_time_share_alert * WEB.alert_min).sum() / al
        l2 = (WEB.L2_time_share_alert * WEB.alert_min).sum() / al
        d.p(x(f'Across {len(WEB)} sessions ({WEB.minutes.sum():.0f} minutes) every acted drowsy episode raised the siren; during alert time '
              f'the level-1 warning was on {l1:.0%} and the siren {l2:.0%} of the time, and normal driving, mirror checks and talking gave no '
              'siren. Fixes were accepted only if they also held on the full benchmark, which is where the new operating point comes from.',
              f'در {len(WEB)} جلسه ({WEB.minutes.sum():.0f} دقیقه) هر دورهٔ خواب‌آلودگی نمایشی آژیر داد؛ در زمان هوشیاری هشدار سطح ۱ در '
              f'{l1:.0%} و آژیر در {l2:.0%} زمان فعال بود، و رانندگی عادی، نگاه به آینه و صحبت هیچ آژیری ندادند. اصلاح‌ها فقط وقتی پذیرفته شدند '
              'که روی کل ارزیابی دادهٔ مرجع هم برقرار بودند؛ نقطهٔ کار جدید از همین‌جا می‌آید.'))

    d.h(x('7. Discussion and limitations', '۷. بحث و محدودیت‌ها'))
    d.p(x('Four acted drivers and clip-level labels limit every conclusion; we therefore report worst-driver results and live '
          'failures. Most of the gain on typical drivers comes from the calibrated representation learned in training; online '
          'adaptation adds robustness for atypical eyes and corrupted input. EAR alone cannot separate a different driver from a '
          'drowsy one; in a vehicle, ignition and seat signals solve this. Real-world deployment needs near-infrared imaging, many '
          'drivers with physiological ground truth, and event-level alert policies.',
          'چهار رانندهٔ نمایشی و برچسب‌های سطح کلیپ همهٔ نتیجه‌گیری‌ها را محدود می‌کنند؛ از این رو نتیجهٔ بدترین راننده و شکست‌های '
          'زنده را گزارش می‌کنیم. بیشتر بهبود روی رانندگان معمولی از بازنمایی کالیبره‌ای می‌آید که در آموزش یاد گرفته شده؛ تطبیق '
          'برخط برای چشم‌های غیرمعمول و ورودی آسیب‌دیده مقاومت می‌افزاید. EAR به‌تنهایی نمی‌تواند رانندهٔ دیگر را از رانندهٔ '
          'خواب‌آلود جدا کند؛ در خودرو سیگنال‌های استارت و صندلی این مشکل را حل می‌کنند. استقرار واقعی به تصویربرداری مادون قرمز '
          'نزدیک، رانندگان بسیار با معیار فیزیولوژیک واقعی و سیاست هشدار در سطح رویداد نیاز دارد.'))
    d.h(x('8. Conclusion', '۸. نتیجه‌گیری'))
    d.p(x('Label-free per-driver calibration of eye features, kept slow and surrounded by frozen guards, improves drowsiness '
          'detection on unseen drivers without making the system less safe under drowsiness. Live testing is essential: it '
          'revealed failure modes that no benchmark scenario contained.',
          'کالیبراسیون بدون برچسب ویژگی‌های چشم برای هر راننده، اگر کند نگه داشته شود و با محافظ‌های منجمد احاطه شود، تشخیص '
          'خواب‌آلودگی روی رانندگان ناآشنا را بهبود می‌دهد بدون آنکه سامانه را در خواب‌آلودگی ناایمن‌تر کند. آزمون زنده ضروری است: '
          'حالت‌های شکستی را آشکار کرد که هیچ سناریوی دادهٔ مرجع در بر نداشت.'))
    d.h(x('References', 'منابع'))
    d.ul(['[1] Ajayi et al., "A Subject-Independent Temporal Framework for Behavioural Eye-Based Driver Drowsiness Detection", Sensors 26(19):6193, 2026.',
          '[2] Soukupová & Čech, "Real-Time Eye Blink Detection using Facial Landmarks", CVWW 2016.',
          '[3] Weng et al., "Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network", ACCV Workshops 2016.',
          '[4] Press et al., "RDumb: A simple approach that questions our progress in continual test-time adaptation", NeurIPS 2023.',
          '[5] Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021.',
          '[6] Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS 2017.'])
    return d


# ============================================================================ business plan
def business_plan(lang):
    x = lambda en, fa: fa if lang == 'fa' else en
    d = Doc(lang)
    d.title(x('Business plan: a self-calibrating driver drowsiness and distraction monitor',
              'طرح کسب‌وکار: پایشگر خودکالیبرهٔ خواب‌آلودگی و حواس‌پرتی راننده'))
    d.sub(x(f'{TEAM["en"]} · prepared for the Kerman Motor problem-driven AI competition · Azar 1405',
            f'{TEAM["fa"]} · تهیه‌شده برای رقابت مسئله‌محور هوش مصنوعی کرمان‌موتور · آذر ۱۴۰۵'))
    d.h(x('1. Executive summary', '۱. خلاصهٔ مدیریتی'))
    d.p(x('Driver fatigue and distraction kill. Iran\'s Legal Medicine Organization has recently reported around 19,500–20,000 '
          'road deaths a year, and fatigue is a recognised contributor to serious crashes. In the European Union, drowsiness '
          'warnings and, since July 2026, advanced driver distraction warnings are mandatory in all new cars, which turns driver '
          'monitoring from an option into standard equipment for any manufacturer that exports or follows EU-style safety rules.',
          'خستگی و حواس‌پرتی راننده جان می‌گیرد. سازمان پزشکی قانونی ایران در سال‌های اخیر حدود ۱۹٬۵۰۰ تا ۲۰٬۰۰۰ کشتهٔ جاده‌ای در '
          'سال گزارش کرده و خستگی از عوامل شناخته‌شدهٔ تصادف‌های جدی است. در اتحادیهٔ اروپا هشدار خواب‌آلودگی و از تیر ۲۰۲۶ هشدار '
          'پیشرفتهٔ حواس‌پرتی راننده در همهٔ خودروهای نو الزامی است؛ این یعنی پایش راننده برای هر خودروسازی که صادرات دارد یا از '
          'استانداردهای ایمنی اروپایی پیروی می‌کند، از گزینهٔ جانبی به تجهیز استاندارد تبدیل شده است.'))
    d.p(x('We offer the decision software of a driver monitoring system (DMS): a detector that calibrates itself to each driver '
          'within about two minutes, without labels or a set-up routine, and keeps a frozen safety model that adapting cannot '
          'switch off. It runs on a CPU at a fraction of a millisecond per frame and needs only eye measurements from any camera. '
          'The working prototype is public at ' + URL + '.',
          'ما نرم‌افزار تصمیم‌گیری یک سامانهٔ پایش راننده (DMS) ارائه می‌کنیم: آشکارسازی که در حدود دو دقیقه، بدون برچسب و بدون '
          'مرحلهٔ تنظیم، خود را با هر راننده کالیبره می‌کند و یک مدل ایمنی منجمد دارد که تطبیق نمی‌تواند آن را خاموش کند. روی CPU '
          'با کسری از میلی‌ثانیه برای هر فریم اجرا می‌شود و فقط به اندازه‌گیری چشم از هر دوربینی نیاز دارد. نمونهٔ کارا به‌صورت '
          'عمومی در ' + URL + ' در دسترس است.'))
    d.table([x('Item', 'مورد'), x('Summary', 'خلاصه')], [
        [x('Product', 'محصول'), x('Software module (SDK) for drowsiness and distraction warning; fleet retrofit kit as a second line',
                                  'ماژول نرم‌افزاری (SDK) هشدار خواب‌آلودگی و حواس‌پرتی؛ کیت نصب پس از فروش برای ناوگان به‌عنوان خط دوم')],
        [x('Customers', 'مشتریان'), x('Vehicle manufacturers and their tier-1 suppliers (first: Kerman Motor); bus, truck and taxi fleets',
                                      'خودروسازان و تأمین‌کنندگان ردهٔ اول آن‌ها (نخست کرمان‌موتور)؛ ناوگان اتوبوس، کامیون و تاکسی')],
        [x('Advantage', 'مزیت'), x('Self-calibration to each driver, safety-guarded adaptation (tested for unsafe adaptation), very low compute, privacy by design',
                                   'خودکالیبراسیون برای هر راننده، تطبیق با محافظ ایمنی (آزموده‌شده از نظر تطبیق ناایمن)، محاسبات بسیار کم، حریم خصوصی از پایه')],
        [x('Revenue', 'درآمد'), x('Per-vehicle licence for OEMs; hardware + monthly subscription for fleets',
                                  'مجوز به ازای هر خودرو برای خودروسازان؛ سخت‌افزار و اشتراک ماهانه برای ناوگان')],
        [x('Ask', 'درخواست'), x('A pilot with Kerman Motor: in-cabin data collection, integration on one model, joint validation',
                                'یک طرح آزمایشی با کرمان‌موتور: گردآوری دادهٔ داخل کابین، یکپارچه‌سازی روی یک مدل خودرو، اعتبارسنجی مشترک')],
    ], x('Table 1. At a glance.', 'جدول ۱. در یک نگاه.'))

    d.h(x('2. Problem', '۲. مسئله'))
    d.ul([x('Drowsy and distracted driving causes crashes that the driver does not see coming; long-distance drivers and night '
            'driving are most exposed.',
            'رانندگی در حالت خواب‌آلودگی یا حواس‌پرتی تصادف‌هایی می‌سازد که راننده پیش‌بینی‌شان نمی‌کند؛ رانندگان مسیرهای طولانی و '
            'رانندگی شبانه بیشترین در معرض خطرند.'),
          x('Existing systems are often tuned on an "average" face. People differ in eye size, glasses and posture, which causes '
            'false alarms for some drivers and missed alarms for others; drivers switch off systems that cry wolf.',
            'سامانه‌های موجود اغلب برای یک چهرهٔ «میانگین» تنظیم شده‌اند. افراد در اندازهٔ چشم، عینک و حالت نشستن متفاوت‌اند و '
            'نتیجه، هشدار کاذب برای برخی و هشدار نداده برای برخی دیگر است؛ رانندگان سامانه‌ای را که بی‌جا هشدار می‌دهد خاموش می‌کنند.'),
          x('Systems that learn the driver online face a safety problem: learning while the driver is drowsy can teach the system '
            'that drowsiness is normal.',
            'سامانه‌هایی که راننده را به‌صورت برخط یاد می‌گیرند با مسئلهٔ ایمنی روبه‌رو هستند: یادگیری در حالت خواب‌آلودگی ممکن است '
            'خواب‌آلودگی را «عادی» جلوه دهد.'),
          x('Manufacturers need solutions that meet EU-style regulation and Euro NCAP-style testing, run on low-cost hardware and '
            'respect privacy.',
            'خودروسازان به راه‌حلی نیاز دارند که با مقررات اروپایی و آزمون‌های سبک Euro NCAP سازگار باشد، روی سخت‌افزار ارزان اجرا '
            'شود و حریم خصوصی را رعایت کند.')])
    d.h(x('3. Solution', '۳. راه‌حل'))
    d.ul([x('Automatic per-driver calibration from the first minutes of driving, without any set-up or labels.',
            'کالیبراسیون خودکار برای هر راننده از نخستین دقیقه‌های رانندگی، بدون هیچ تنظیم یا برچسبی.'),
          x('Safety architecture: frozen models, rollback when adaptation looks wrong, driver profiles that return when the driver '
            'returns, and uncertainty that can only escalate a warning.',
            'معماری ایمنی: مدل‌های منجمد، بازگردانی وقتی تطبیق نادرست به نظر می‌رسد، بازگشت پروفایل با بازگشت راننده، و عدم '
            'قطعیتی که فقط می‌تواند هشدار را تشدید کند.'),
          x('Two-level alerts: a visual "check driver" warning and an audible alarm that is tied to visible eye evidence, so '
            'drivers can relate every alarm to their own state.',
            'هشدار دوسطحی: هشدار دیداری «بررسی راننده» و آژیر صوتی که به شواهد چشمی آشکار گره خورده تا راننده هر آژیر را با '
            'وضعیت خودش مرتبط بداند.'),
          x('Distraction: a head-pose gate distinguishes looking down at a phone from closing the eyes and raises a separate '
            'eyes-off-road warning, the behaviour EU distraction-warning rules target.',
            'حواس‌پرتی: دروازهٔ وضعیت سر نگاه به گوشی را از بستن چشم جدا می‌کند و هشدار جداگانهٔ «چشم از جاده برداشته شده» می‌دهد؛ '
            'همان رفتاری که مقررات اروپایی هشدار حواس‌پرتی هدف گرفته‌اند.'),
          x(f'Efficiency: about {us_frame:.0f} µs per frame on a laptop CPU; the per-driver state is a few kilobytes.',
            f'کارایی: حدود {us_frame:.0f} میکروثانیه برای هر فریم روی CPU لپ‌تاپ؛ وضعیت هر راننده چند کیلوبایت است.'),
          x('Privacy: only eye and head-angle numbers are processed; no images need to be stored or transmitted.',
            'حریم خصوصی: فقط اعداد چشم و زاویهٔ سر پردازش می‌شوند؛ نیازی به ذخیره یا ارسال تصویر نیست.')])
    d.p(x('Installation. In the carmaker version the software runs on an existing processor and uses a near-infrared camera on the '
          'steering column or behind the wheel. The retrofit kit for fleets is a camera, a small computer powered from the 12 V ignition '
          'line, a CAN connection (speed, ignition, doors) and a buzzer or display; fitting takes four steps and there is no calibration '
          'step for drivers, because the system learns each driver by itself (technical documentation, Section 10).',
          'نصب. در نسخهٔ خودروساز نرم‌افزار روی پردازندهٔ موجود اجرا می‌شود و از دوربین مادون قرمز نزدیک روی ستون فرمان یا پشت فرمان '
          'استفاده می‌کند. کیت ناوگان شامل دوربین، رایانهٔ کوچکی که از خط ۱۲ ولت سوئیچ تغذیه می‌شود، اتصال CAN (سرعت، سوئیچ، درها) '
          'و بوق یا نمایشگر است؛ نصب در چهار گام انجام می‌شود و برای رانندگان مرحلهٔ کالیبراسیون ندارد، چون سامانه هر راننده را خودش '
          'یاد می‌گیرد (مستندات فنی، بخش ۱۰).'))
    d.h(x('4. Evidence', '۴. شواهد'))
    d.p(x(f'On drivers never seen in training, the system reaches AUROC {f(K["auc_a"])} (published result on the same data: 0.626) '
          f'and raises the worst driver\'s AUROC from {f(K["worst_s"])} to {f(K["worst_a"])} compared with a model without '
          f'self-calibration. For unusually small eyes, the case calibration exists for, AUROC rises from {f(K["e75_s"])} to '
          f'{f(K["e75_a"])}. During long drowsy periods the adaptive system\'s detection rate does not decline. In live webcam tests '
          'every acted microsleep, heavy-eyelid episode and nod raised the alarm, while normal driving, mirror checks, talking and '
          'phone use gave none; the remaining false warnings on real faces (frequent blinking) are the main engineering task for the '
          'pilot.',
          f'روی رانندگانی که در آموزش دیده نشده‌اند، سامانه به AUROC {f(K["auc_a"])} می‌رسد (نتیجهٔ منتشرشده روی همین داده: 0.626) '
          f'و AUROC بدترین راننده را در مقایسه با مدل بدون خودکالیبراسیون از {f(K["worst_s"])} به {f(K["worst_a"])} می‌رساند. برای '
          f'چشم‌های غیرمعمول کوچک، یعنی همان موردی که کالیبراسیون برایش ساخته شده، AUROC از {f(K["e75_s"])} به {f(K["e75_a"])} '
          'می‌رسد. در دوره‌های طولانی خواب‌آلودگی نرخ تشخیص سامانهٔ تطبیقی کاهش نمی‌یابد. در آزمون‌های زندهٔ وب‌کم هر ریزخواب، پلک '
          'سنگین و چرت سر نمایشی آژیر داد، در حالی که رانندگی عادی، نگاه به آینه، صحبت و استفاده از گوشی هیچ آژیری ندادند؛ هشدارهای '
          'کاذب باقی‌مانده روی چهرهٔ واقعی (پلک‌زدن مکرر) مهم‌ترین کار مهندسی طرح آزمایشی است.'))
    d.h(x('5. Market', '۵. بازار'))
    d.p(x('Industry estimates put the automotive DMS market at roughly USD 2.9 billion in 2025, growing about 8–9% a year (Global '
          'Market Insights; other firms give USD 1.4–3.4 billion depending on scope). Growth is driven by regulation (EU General '
          'Safety Regulation, Euro NCAP driver-state monitoring), commercial-fleet safety programmes and insurance.',
          'برآوردهای صنعتی اندازهٔ بازار DMS خودرو را در سال ۲۰۲۵ حدود ۲٫۹ میلیارد دلار با رشد سالانهٔ حدود ۸ تا ۹ درصد می‌دانند '
          '(Global Market Insights؛ مؤسسه‌های دیگر بسته به دامنهٔ تعریف ۱٫۴ تا ۳٫۴ میلیارد دلار). محرک رشد، مقررات (مقررات عمومی '
          'ایمنی اتحادیهٔ اروپا، پایش وضعیت راننده در Euro NCAP)، برنامه‌های ایمنی ناوگان تجاری و بیمه است.'))
    d.table([x('Segment', 'بخش بازار'), x('Need', 'نیاز'), x('Our offer', 'پیشنهاد ما')], [
        [x('Domestic OEMs (Kerman Motor first)', 'خودروسازان داخلی (نخست کرمان‌موتور)'), x('Meet export and safety-rating requirements at low cost', 'برآوردن الزامات صادرات و رتبه‌بندی ایمنی با هزینهٔ کم'), x('Licensed software module on the OEM\'s camera and ECU', 'ماژول نرم‌افزاری دارای مجوز روی دوربین و ECU خودروساز')],
        [x('Bus and truck fleets', 'ناوگان اتوبوس و کامیون'), x('Fatigue on long routes, liability, insurance', 'خستگی در مسیرهای طولانی، مسئولیت، بیمه'), x('Retrofit kit: camera + small computer + fleet dashboard', 'کیت نصب: دوربین، رایانهٔ کوچک و داشبورد ناوگان')],
        [x('Taxi and ride-hailing', 'تاکسی و تاکسی اینترنتی'), x('Night and long shifts', 'شیفت‌های شبانه و طولانی'), x('Retrofit kit or phone-mount app (driver-facing camera)', 'کیت نصب یا اپلیکیشن روی گوشیِ نصب‌شده رو به راننده')],
        [x('Insurers', 'بیمه‌گران'), x('Risk data and loss reduction', 'دادهٔ ریسک و کاهش خسارت'), x('Aggregated fatigue-event statistics (with driver consent)', 'آمار تجمیعی رویدادهای خستگی (با رضایت راننده)')],
    ], x('Table 2. Target segments.', 'جدول ۲. بخش‌های هدف.'))
    d.h(x('6. Competition', '۶. رقبا'))
    d.table([x('Player type', 'نوع بازیگر'), x('Examples', 'نمونه‌ها'), x('Our position', 'جایگاه ما')], [
        [x('Global DMS specialists', 'متخصصان جهانی DMS'), 'Seeing Machines, Smart Eye, Cipia', x('Mature but costly and hard to access for domestic OEMs; we offer a local, adaptable, low-compute alternative', 'بالغ اما گران و برای خودروسازان داخلی دیر در دسترس؛ ما جایگزین بومی، تطبیق‌پذیر و کم‌محاسبه ارائه می‌دهیم')],
        [x('Tier-1 suppliers', 'تأمین‌کنندگان ردهٔ اول'), x('Large automotive electronics suppliers', 'تأمین‌کنندگان بزرگ الکترونیک خودرو'), x('Potential partners: our module can run on their hardware', 'شرکای بالقوه: ماژول ما روی سخت‌افزار آن‌ها اجرا می‌شود')],
        [x('Aftermarket devices', 'دستگاه‌های پس از فروش'), x('Dashcam-style fatigue alarms', 'هشداردهنده‌های خستگی شبیه دوربین خودرو'), x('Usually fixed thresholds without personalisation; we add self-calibration and safety guarantees', 'معمولاً آستانهٔ ثابت بدون شخصی‌سازی؛ ما خودکالیبراسیون و تضمین ایمنی می‌افزاییم')],
    ], x('Table 3. Competitive landscape.', 'جدول ۳. فضای رقابت.'))
    d.h(x('7. Business model and pricing (illustrative)', '۷. مدل کسب‌وکار و قیمت‌گذاری (نمونه)'))
    d.p(x('The figures below are planning assumptions for discussion, not quotes.', 'ارقام زیر فرض‌های برنامه‌ریزی برای گفت‌وگو هستند، نه قیمت قطعی.'))
    d.table([x('Line', 'خط درآمدی'), x('Price assumption', 'فرض قیمت'), x('Cost driver', 'عامل هزینه')], [
        [x('OEM software licence', 'مجوز نرم‌افزار خودروساز'), x('USD 5–15 per vehicle, plus integration fee per model', '۵ تا ۱۵ دلار برای هر خودرو، به‌علاوهٔ هزینهٔ یکپارچه‌سازی برای هر مدل'), x('Engineering support, validation', 'پشتیبانی مهندسی، اعتبارسنجی')],
        [x('Fleet retrofit kit', 'کیت ناوگان'), x('Hardware near cost (about USD 100–150 equivalent) + monthly subscription per vehicle', 'سخت‌افزار نزدیک به قیمت تمام‌شده (معادل حدود ۱۰۰ تا ۱۵۰ دلار) و اشتراک ماهانه برای هر خودرو'), x('Camera and edge computer, installation, cloud dashboard', 'دوربین و رایانهٔ لبه، نصب، داشبورد ابری')],
        [x('Data and validation services', 'خدمات داده و اعتبارسنجی'), x('Per project', 'پروژه‌ای'), x('In-cabin data collection and labelling', 'گردآوری و برچسب‌زنی دادهٔ داخل کابین')],
    ], x('Table 4. Revenue lines.', 'جدول ۴. خطوط درآمدی.'))
    d.h(x('8. Go-to-market and roadmap', '۸. ورود به بازار و نقشهٔ راه'))
    d.table([x('Phase', 'مرحله'), x('Timing', 'زمان'), x('Milestones', 'نقاط عطف')], [
        [x('0. Prototype', '۰. نمونهٔ اولیه'), x('Done', 'انجام‌شده'), x('Algorithm, leave-one-driver-out validation, public web prototype, live tests', 'الگوریتم، اعتبارسنجی با کنار گذاشتن هر راننده، نمونهٔ وب عمومی، آزمون زنده')],
        [x('1. Pilot with Kerman Motor', '۱. طرح آزمایشی با کرمان‌موتور'), x('6 months', '۶ ماه'), x('Near-infrared in-cabin data from 50–100 drivers (day/night, glasses), integration on one model, false alarms per hour on real drives', 'دادهٔ مادون قرمز نزدیک داخل کابین از ۵۰ تا ۱۰۰ راننده (روز و شب، با عینک)، یکپارچه‌سازی روی یک مدل، سنجش هشدار کاذب در هر ساعت رانندگی واقعی')],
        [x('2. Fleet pilot', '۲. طرح آزمایشی ناوگان'), x('6–12 months', '۶ تا ۱۲ ماه'), x('Retrofit kit on 20–50 buses or trucks, dashboard, event-level alert policy', 'نصب کیت روی ۲۰ تا ۵۰ اتوبوس یا کامیون، داشبورد، سیاست هشدار در سطح رویداد')],
        [x('3. Productisation', '۳. محصول‌سازی'), x('12–24 months', '۱۲ تا ۲۴ ماه'), x('Embedded port (C/C++, compiled trees), functional-safety process (ISO 26262 / SOTIF), Euro NCAP-style testing, series supply', 'انتقال به سخت‌افزار نهفته (C/C++، درخت‌های کامپایل‌شده)، فرایند ایمنی عملکردی (ISO 26262 و SOTIF)، آزمون سبک Euro NCAP، تأمین انبوه')],
    ], x('Table 5. Roadmap.', 'جدول ۵. نقشهٔ راه.'))
    d.h(x('9. Team and resources', '۹. تیم و منابع'))
    d.p(x('Team Momentum (Mahdi Abbasi, Kimiya Yousefi) builds the machine-learning core, evaluation and software. For the pilot we '
          'need: access to a test vehicle and the OEM\'s camera platform, an embedded engineer, a data-collection protocol with '
          'physiological ground truth (e.g. sleepiness scales and reaction-time tests), and an automotive safety advisor.',
          'تیم مومنتوم (مهدی عباسی، کیمیا یوسفی) هستهٔ یادگیری ماشین، ارزیابی و نرم‌افزار را می‌سازد. برای طرح آزمایشی نیاز داریم '
          'به: دسترسی به خودروی آزمون و بستر دوربین خودروساز، یک مهندس سامانه‌های نهفته، پروتکل گردآوری داده با معیار فیزیولوژیک '
          'واقعی (مانند مقیاس‌های خواب‌آلودگی و آزمون زمان واکنش) و یک مشاور ایمنی خودرو.'))
    d.h(x('10. Risks and mitigation', '۱۰. ریسک‌ها و راهکارها'))
    d.table([x('Risk', 'ریسک'), x('Mitigation', 'راهکار')], [
        [x('False alarms on real drivers', 'هشدار کاذب روی رانندگان واقعی'), x('Pilot data, event-level alert policy, eye-evidence requirement for audible alarms, head-pose gate', 'دادهٔ طرح آزمایشی، سیاست هشدار در سطح رویداد، الزام شواهد چشمی برای آژیر صوتی، دروازهٔ وضعیت سر')],
        [x('Limited training data (4 acted drivers so far)', 'دادهٔ آموزشی محدود (تاکنون ۴ رانندهٔ نمایشی)'), x('Collect in-cabin data in the pilot; self-calibration reduces dependence on large datasets', 'گردآوری دادهٔ داخل کابین در طرح آزمایشی؛ خودکالیبراسیون وابستگی به داده‌های بزرگ را کم می‌کند')],
        [x('Hardware and night conditions', 'سخت‌افزار و شرایط شب'), x('Near-infrared camera with illumination; the algorithm only needs eye measurements', 'دوربین مادون قرمز نزدیک با نوردهی؛ الگوریتم فقط به اندازه‌گیری چشم نیاز دارد')],
        [x('Regulation and certification effort', 'هزینهٔ مقررات و گواهی‌گیری'), x('Follow ISO 26262 / SOTIF from phase 3; partner with a tier-1 supplier', 'پیروی از ISO 26262 و SOTIF از مرحلهٔ ۳؛ همکاری با تأمین‌کنندهٔ ردهٔ اول')],
        [x('Privacy concerns', 'نگرانی حریم خصوصی'), x('On-board processing, no image storage, aggregated statistics only with consent', 'پردازش درون خودرو، بدون ذخیرهٔ تصویر، آمار تجمیعی فقط با رضایت')],
    ], x('Table 6. Risks.', 'جدول ۶. ریسک‌ها.'))
    d.h(x('11. Impact', '۱۱. اثرگذاری'))
    d.p(x('The impact of this project can be measured at two levels: human and economic. At the human level, with close to twenty '
          'thousand road deaths a year, a system that drivers trust and do not switch off leads directly to fewer fatalities; and '
          'driver trust is exactly what self-calibration and explainable warnings are built for. At the economic level, a low-cost, '
          'low-compute monitor turns driver monitoring from equipment of luxury cars into a widespread capability for domestic fleets '
          'and domestically produced vehicles, and eases the domestic carmaker\'s path to compliance with European regulations. The '
          'project\'s impact therefore lies not in laboratory numbers, but in driver acceptance and in widening its market.',
          'اثرگذاری این طرح در دو سطح قابل سنجش است: انسانی و اقتصادی. در سطح انسانی، با نزدیک به بیست هزار کشتهٔ جاده‌ای در سال، '
          'سامانه‌ای که راننده به آن اعتماد کند و خاموشش نکند، مستقیماً به کاهش تلفات می‌انجامد؛ و اعتماد راننده دقیقاً همان چیزی '
          'است که خودکالیبراسیون و توضیح‌پذیری هشدارها برای آن ساخته شده‌اند. در سطح اقتصادی، پایشگری ارزان و کم‌محاسبه، پایش راننده '
          'را از تجهیز خودروهای لوکس به قابلیتی فراگیر برای ناوگان داخلی و خودروهای تولید داخل تبدیل می‌کند و مسیر انطباق با مقررات '
          'اروپایی را برای خودروساز داخلی هموار می‌سازد. به این ترتیب، اثرگذاری طرح نه در عددهای آزمایشگاهی، بلکه در پذیرش راننده و '
          'گسترش بازار آن است.'))
    d.h(x('Sources', 'منابع'))
    d.ul([x('Iran road deaths: Legal Medicine Organization figures as reported by ISNA (2024–2025).',
            'کشته‌های جاده‌ای ایران: آمار سازمان پزشکی قانونی به نقل از ایسنا (۲۰۲۴ تا ۲۰۲۵).'),
          x('DMS market: Global Market Insights, automotive driver monitoring system market report (2025); other estimates from Fortune Business Insights and 360iResearch.',
            'بازار DMS: گزارش Global Market Insights دربارهٔ بازار سامانهٔ پایش راننده (۲۰۲۵)؛ برآوردهای دیگر از Fortune Business Insights و 360iResearch.'),
          x('EU rules: Regulation (EU) 2019/2144 (General Safety Regulation); European Commission, "Safer cars, safer roads: new rules take effect", 7 July 2026.',
            'مقررات اروپا: Regulation (EU) 2019/2144 (مقررات عمومی ایمنی)؛ کمیسیون اروپا، «خودروهای ایمن‌تر، جاده‌های ایمن‌تر: قواعد جدید اجرایی شد»، ۷ ژوئیهٔ ۲۰۲۶.')])
    return d


# ============================================================================ judges' guide
def judges_guide(lang):
    x = lambda en, fa: fa if lang == 'fa' else en
    d = Doc(lang)
    d.title(x('Judges\' guide: what we submitted and where to find it', 'راهنمای داوران: چه تحویل داده‌ایم و کجا ببینید'))
    d.sub(x(f'Challenge DMS-01 · {TEAM["en"]} · Azar 1405', f'چالش DMS-01 · {TEAM["fa"]} · آذر ۱۴۰۵'))
    d.h(x('1. The deliverables requested by the booklet', '۱. تحویلی‌های درخواستی دفترچه'))
    d.table([x('Folder', 'پوشه'), x('Content', 'محتوا'), x('Booklet item', 'مورد دفترچه')], [
        ['1_technical_report', x('Technical report, Word and PDF, in Persian and English: architecture, learning method, self-calibration, '
                                 'safe adaptation strategy, validation results; all 14 metrics and a compliance table (Section 10)',
                                 'گزارش فنی Word و PDF به فارسی و انگلیسی: معماری، روش یادگیری، خودکالیبراسیون، راهبرد تطبیق ایمن، نتایج '
                                 'اعتبارسنجی؛ هر ۱۴ شاخص و جدول انطباق (بخش ۱۰)'), x('Deliverable 1 (35 points)', 'تحویلی ۱ (۳۵ امتیاز)')],
        ['2_source_code.zip', x('Complete Python source: model, online self-calibration, evaluation (D01–D12), software prototype; '
                                'README with the run order', 'کد کامل پایتون: مدل، خودکالیبراسیون برخط، ارزیابی (D01 تا D12)، نمونهٔ نرم‌افزاری؛ '
                                'README با ترتیب اجرا'), x('Deliverable 2 (35 points)', 'تحویلی ۲ (۳۵ امتیاز)')],
    ], x('Table 1. Requested deliverables, in the booklet\'s format.', 'جدول ۱. تحویلی‌های درخواستی، با قالب دفترچه.'))
    d.h(x('2. Beyond the requested deliverables', '۲. فراتر از تحویلی‌های درخواستی'))
    d.p(x('We built more than the booklet asks for. Each item below supports a claim in the report; we invite you to try them.',
          'بیش از آنچه دفترچه خواسته ساخته‌ایم. هر مورد زیر پشتوانهٔ یکی از ادعاهای گزارش است؛ از شما دعوت می‌کنیم آن‌ها را امتحان کنید.'))
    d.table([x('What', 'چه چیزی'), x('Where', 'کجا'), x('Why it matters', 'چرا مهم است')], [
        [x('Demo video (3.5 min, Persian narration)', 'ویدئوی نمایشی (۳٫۵ دقیقه، با گفتار فارسی)'), '4_demo_video',
         x('The live app in action: driver replay, and a real webcam test with a microsleep alarm', 'برنامهٔ زنده در عمل: بازپخش راننده و آزمون واقعی وب‌کم با آژیر ریزخواب')],
        [x('Live web app', 'برنامهٔ وب زنده'), URL, x('Persian and English, works on phones; nothing to install', 'فارسی و انگلیسی، روی تلفن همراه؛ بدون نصب')],
        [x('Driver replay (simulation)', 'بازپخش راننده (شبیه‌سازی)'), URL + '/replay.html',
         x('Frame-by-frame replay of drivers the system never saw: eyes drawn from the data, risk, warnings, what it learned, adaptation events',
           'بازپخش فریم‌به‌فریم رانندگانی که سامانه ندیده: چشم‌های رسم‌شده از داده، ریسک، هشدارها، آنچه آموخته، رویدادهای تطبیق')],
        [x('Live webcam test', 'آزمون زندهٔ وب‌کم'), URL + '/live.html',
         x('The system learns your eyes in about two minutes; only eye measurements leave the browser, no video',
           'سامانه چشم‌های شما را در حدود دو دقیقه یاد می‌گیرد؛ فقط اندازه‌گیری چشم از مرورگر خارج می‌شود، نه ویدئو')],
        [x('Real-world validation', 'اعتبارسنجی در دنیای واقعی'), x('Report, Section 7', 'گزارش، بخش ۷'),
         x('Nine scripted webcam driving scenarios; five failure modes found and fixed; before/after results', 'نُه سناریوی رانندگی با وب‌کم؛ پنج حالت شکست پیدا و رفع شد؛ نتایج پیش و پس')],
        [x('Technical documentation', 'مستندات فنی'), '3_documents/' + lang, x('Architecture, modules, API, deployment, in-vehicle installation', 'معماری، ماژول‌ها، API، استقرار، نصب در خودرو')],
        [x('Research paper', 'مقالهٔ پژوهشی'), '3_documents/' + lang, x('The method and results in paper form', 'روش و نتایج به شکل مقاله')],
        [x('Business plan', 'طرح کسب‌وکار'), '3_documents/' + lang, x('Market, product, pilot with Kerman Motor, roadmap, risks', 'بازار، محصول، طرح آزمایشی با کرمان‌موتور، نقشهٔ راه، ریسک‌ها')],
        [x('Public code repository', 'مخزن عمومی کد'), 'github.com/Mahdi-Abbasi-2001/dms01-adaptive-drowsiness', x('Full development history', 'تاریخچهٔ کامل توسعه')],
    ], x('Table 2. Extra material.', 'جدول ۲. مطالب افزوده.'))
    d.h(x('3. Try it in three minutes', '۳. در سه دقیقه امتحان کنید'))
    d.ul([x(f'Open {URL}/live.html in Chrome on a laptop, press "Start camera" and allow camera access.',
            f'صفحهٔ {URL}/live.html را در Chrome روی لپ‌تاپ باز کنید، «روشن کردن دوربین» را بزنید و اجازهٔ دسترسی بدهید.'),
          x('Look at the screen normally for about two minutes: the learning bar fills as the system learns your eyes.',
            'حدود دو دقیقه عادی به صفحه نگاه کنید: نوار یادگیری با یادگیری چشم‌های شما پر می‌شود.'),
          x('Close your eyes for 2–3 seconds: the drowsiness alarm appears (about 2 s after the eyes close).',
            'چشم‌هایتان را ۲ تا ۳ ثانیه ببندید: هشدار خواب‌آلودگی ظاهر می‌شود (حدود ۲ ثانیه پس از بسته شدن چشم).'),
          x('Look down at your phone for a few seconds: the purple LOOKING DOWN warning appears instead of a drowsiness alarm.',
            'چند ثانیه به گوشی نگاه کنید: به جای هشدار خواب‌آلودگی، هشدار بنفش «نگاه به پایین» ظاهر می‌شود.'),
          x('The charts explain themselves: your eye openness against your learned normal, and the risk against the warning threshold.',
            'نمودارها خودشان را توضیح می‌دهند: باز بودن چشم شما در برابر حالت عادی آموخته‌شده، و ریسک در برابر آستانهٔ هشدار.')])
    d.h(x('4. Key results at a glance', '۴. نتایج اصلی در یک نگاه'))
    rows = [[x('New drivers (D01): AUROC / worst driver', 'رانندگان جدید (D01): AUROC / بدترین راننده'), f'{f(K["auc_a"])} / {f(K["worst_a"])}', x(f'static model {f(K["auc_s"])} / {f(K["worst_s"])}; published 0.626', f'مدل ثابت {f(K["auc_s"])} / {f(K["worst_s"])}؛ نتیجهٔ منتشرشده 0.626')],
            [x('Recall / false-alarm rate / macro-F1 (level 1)', 'نرخ تشخیص / هشدار کاذب / Macro-F1 (سطح ۱)'), f'{f(K["rec_a"])} / {f(K["far_a"])} / {f(K["f1_a"])}', x(f'static {f(mean(D, "static", "recall"))} / {f(K["far_s"])} / {f(K["f1_s"])}', f'ثابت {f(mean(D, "static", "recall"))} / {f(K["far_s"])} / {f(K["f1_s"])}')],
            [x('Unsafe adaptation (recall lost to adaptation)', 'تطبیق ناایمن (نرخ تشخیص ازدست‌رفته به‌خاطر تطبیق)'), f'{unsafe_loss:.3f}', x('adaptive recall does not decline during long drowsiness', 'نرخ تشخیص تطبیقی در خواب‌آلودگی طولانی کاهش نمی‌یابد')],
            [x('Inference / adaptation time on a CPU', 'زمان استنتاج / تطبیق روی CPU'), f'{us_frame:.0f} / {AT["adaptation_us_per_frame"]:.0f} µs' if AT else f'{us_frame:.0f} µs', x('per frame; budget at 30 fps is 33,000 µs', 'برای هر فریم؛ بودجه در ۳۰ فریم بر ثانیه ۳۳٬۰۰۰ میکروثانیه است')]]
    if WEB is not None:
        al = WEB.alert_min.sum()
        rows.append([x('Webcam: acted drowsy episodes detected', 'وب‌کم: تشخیص دوره‌های خواب‌آلودگی نمایشی'), x('all', 'همه'),
                     x(f'{len(WEB)} sessions, {WEB.minutes.sum():.0f} min; siren during alert time {(WEB.L2_time_share_alert * WEB.alert_min).sum() / al:.0%}',
                       f'{len(WEB)} جلسه، {WEB.minutes.sum():.0f} دقیقه؛ آژیر در زمان هوشیاری {(WEB.L2_time_share_alert * WEB.alert_min).sum() / al:.0%}')])
    d.table([x('Measure', 'معیار'), x('Result', 'نتیجه'), x('Context', 'زمینه')], rows,
            x('Table 3. From the report (Sections 5 and 7).', 'جدول ۳. برگرفته از گزارش (بخش‌های ۵ و ۷).'))
    return d


if __name__ == '__main__':
    for lang in ('en', 'fa'):
        out = HERE / lang
        out.mkdir(exist_ok=True)
        sfx = '' if lang == 'en' else '_fa'
        tech_doc(lang).build(out / f'DMS01_technical_documentation{sfx}')
        paper(lang).build(out / f'DMS01_paper{sfx}', columns=2, serif=lang == 'en', docx_font='Times New Roman' if lang == 'en' else 'Calibri')
        business_plan(lang).build(out / f'DMS01_business_plan{sfx}')
        judges_guide(lang).build(out / f'DMS01_judges_guide{sfx}')
