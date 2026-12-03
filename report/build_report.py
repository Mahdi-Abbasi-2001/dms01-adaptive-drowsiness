"""Build the DMS-01 technical report in English and Persian (Word + PDF each) from results/ and report/fig/.

Usage: python3 report/build_report.py [results_dir]
Writes report/DMS01_technical_report.{docx,pdf} and report/DMS01_technical_report_fa.{docx,pdf}.
PDF is produced by headless Chrome from the same content (HTML).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from docgen import Doc  # noqa: E402

R = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'results/full')
FIG = HERE / 'fig'
TEAM = {'en': 'Team Momentum: Mahdi Abbasi, Kimiya Yousefi', 'fa': 'تیم مومنتوم (Momentum): مهدی عباسی، کیمیا یوسفی'}

M = pd.read_csv(R / 'metrics_lodo.csv')
U = pd.read_csv(R / 'unsafe_adaptation.csv')
E = pd.read_csv(R / 'calibration_events.csv') if (R / 'calibration_events.csv').stat().st_size > 2 else pd.DataFrame()
B = pd.read_csv(R / 'baselines.csv')
T = pd.read_csv(R / 'timing.csv')
MP = pd.read_csv(R / 'metrics_pairs.csv') if (R / 'metrics_pairs.csv').exists() else None
info = json.load(open(R / 'run_info.json'))
P = pickle.load(open(R / 'preds_lodo.pkl', 'rb'))
AT = json.load(open(R / 'adaptation_time.json')) if (R / 'adaptation_time.json').exists() else None
SYS = ['static', 'adapt_off', 'adaptive']
WC, WN = ROOT / 'results' / 'webcam' / 'webcam_eval.csv', ROOT / 'results' / 'webcam' / 'webcam_eval_nogate.csv'
WB = ROOT / 'results' / 'webcam' / 'webcam_eval_before.csv'


def f(x, d=3):
    return '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def mean(scen, sysn, col):
    return M[(M.scenario == scen) & (M.system == sysn)][col].mean()


def worst(scen, sysn, col):
    return M[(M.scenario == scen) & (M.system == sysn)][col].min()


# --------------------------------------------------------------------- statistics
d01 = pd.concat([o.assign(fold=d) for (d, c), o in P.items() if c == 'D01_new_driver'])
d01 = d01[d01.label.notna()]
rng = np.random.default_rng(0)
units = d01.groupby(['fold', 'session']).indices
keys = list(units)
diffs = []
for _ in range(300):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    idx = np.concatenate([units[k] for k in pick])
    y, pa, ps = d01.label.to_numpy()[idx], d01.p.to_numpy()[idx], d01.p_static_sys.to_numpy()[idx]
    if 0 < y.mean() < 1:
        diffs.append(roc_auc_score(y, pa) - roc_auc_score(y, ps))
ci = np.percentile(diffs, [2.5, 97.5])
pooled_a = roc_auc_score(d01.label, d01.p)
pooled_s = roc_auc_score(d01.label, d01.p_static_sys)
r = lambda s, c: mean('D01_new_driver', s, c)
_a = M[(M.scenario == 'D01_new_driver') & (M.system == 'adaptive')]
_s = M[(M.scenario == 'D01_new_driver') & (M.system == 'static')]
u = U.groupby('system')[['recall_first', 'recall_last']].mean()
unsafe_loss = max(0.0, u.loc['adapt_off', 'recall_last'] - u.loc['adaptive', 'recall_last'])
_rob = {sc: mean(sc, 'adaptive', 'auroc') for sc in ('D07_noise_0.02', 'D08_missing_0.3', 'D10_combined')}
fg = ga = gr = None
if MP is not None and len(MP):
    ga = MP[(MP.scenario == 'D06_return') & (MP.system == 'adaptive')].auroc.mean()
    gr = MP[(MP.scenario == 'D06_ref_noB') & (MP.system == 'adaptive')].auroc.mean()
    fg = gr - ga
sup = int(M.suppressed_alarms.sum())
d12 = M[M.scenario == 'D12_high_uncertainty'].groupby('system')[['uncertain_frac', 'recall', 'far']].mean()
us = T.sec_per_frame.mean() * 1e6
size = ROOT / 'models' / 'dms01_system.pkl'
ORDER = [s for s in ['D01_new_driver', 'D02_start_drowsy', 'D03_gradual_drift', 'D03_eye_size_0.75', 'D03_eye_size_1.3',
                     'D04_long_drowsy', 'D07_noise_0.01', 'D07_noise_0.02', 'D07_noise_0.04', 'D08_missing_0.1',
                     'D08_missing_0.3', 'D08_missing_0.5', 'D10_combined', 'D12_high_uncertainty'] if s in set(M.scenario)]


def build(lang):
    x = lambda en, fa: fa if lang == 'fa' else en
    SYSN = {'static': x('Static anchor', 'لنگر ثابت'), 'adapt_off': x('Adaptation off (D11)', 'تطبیق خاموش (D11)'),
            'adaptive': x('Adaptive (ours)', 'تطبیقی (روش ما)')}
    d = Doc(lang)
    H = lambda t, l=1: d.h(t, l)
    Pp, BL, TB, IMG = d.p, d.ul, d.table, d.img

    d.title(x('Safe self-calibrating driver drowsiness detection from eye aspect ratio',
              'تشخیص ایمن و خودکالیبرهٔ خواب‌آلودگی راننده از نسبت ابعاد چشم'))
    d.sub(x(f'Kerman Motor problem-driven AI competition · Challenge DMS-01 · {TEAM["en"]} · Azar 1405',
            f'رقابت مسئله‌محور هوش مصنوعی کرمان‌موتور · چالش DMS-01 · {TEAM["fa"]} · آذر ۱۴۰۵'))

    # ---------------------------------------------------------------- summary
    H(x('Summary', 'خلاصه'))
    Pp(x('We built a driver monitoring system that needs no labels and no manual calibration. It learns each new driver\'s eye '
         'behaviour online from the eye aspect ratio (EAR) alone, and several independent safety mechanisms stop the adaptation '
         'from treating drowsiness as normal. Every result below comes from drivers the system never saw during training '
         '(leave-one-driver-out, LODO).',
         'ما سامانهٔ پایش راننده‌ای ساختیم که به برچسب و کالیبراسیون دستی نیاز ندارد. این سامانه رفتار چشم هر رانندهٔ جدید را '
         'فقط از نسبت ابعاد چشم (EAR) و به‌صورت برخط یاد می‌گیرد و چند سازوکار ایمنی مستقل مانع می‌شوند که تطبیق، خواب‌آلودگی را '
         '«عادی» بپندارد. همهٔ نتایج زیر روی رانندگانی است که سامانه در آموزش ندیده است (کنار گذاشتن هر راننده، LODO).'))
    BL([x(f'New driver (D01): adaptive system AUROC {f(r("adaptive","auroc"))} against {f(r("static","auroc"))} for the static '
          f'non-adaptive model (pooled {f(pooled_a)} vs {f(pooled_s)}; bootstrap 95% CI of the difference '
          f'[{ci[0]:+.3f}, {ci[1]:+.3f}]). For reference, the authors of this dataset report 0.626 for the same task.',
          f'رانندهٔ جدید (D01): AUROC سامانهٔ تطبیقی {f(r("adaptive","auroc"))} در برابر {f(r("static","auroc"))} برای مدل ثابت '
          f'غیرتطبیقی (روی همهٔ فریم‌ها {f(pooled_a)} در برابر {f(pooled_s)}؛ بازهٔ اطمینان ۹۵٪ بوت‌استرپ برای اختلاف '
          f'[{ci[0]:+.3f}, {ci[1]:+.3f}]). برای مقایسه، پدیدآورندگان این داده برای همین کار 0.626 گزارش کرده‌اند.'),
        x(f'Two-level warnings (D01). Level 1, CHECK DRIVER (the warning status): drowsiness recall {f(r("adaptive","recall"))} at '
          f'false-alarm rate {f(r("adaptive","far"))}, macro-F1 {f(r("adaptive","macro_f1"))}; the static model gets '
          f'{f(r("static","recall"))} / {f(r("static","far"))} / {f(r("static","macro_f1"))}. Level 2, DROWSINESS ALARM (risk plus '
          f'visible eye evidence): false-alarm rate {f(r("adaptive","alarm_far"))} at precision {f(r("adaptive","alarm_precision"))}.',
          f'هشدار دوسطحی (D01). سطح ۱، «بررسی راننده» (وضعیت هشدار رسمی): نرخ تشخیص خواب‌آلودگی {f(r("adaptive","recall"))} با نرخ '
          f'هشدار کاذب {f(r("adaptive","far"))} و Macro-F1 برابر {f(r("adaptive","macro_f1"))}؛ مدل ثابت به ترتیب '
          f'{f(r("static","recall"))}، {f(r("static","far"))} و {f(r("static","macro_f1"))}. سطح ۲، «هشدار خواب‌آلودگی» (ریسک به‌علاوهٔ '
          f'شواهد آشکار چشمی): نرخ هشدار کاذب {f(r("adaptive","alarm_far"))} با دقت {f(r("adaptive","alarm_precision"))}.'),
        x(f'Atypical eye geometry, the case self-calibration exists for: with 0.75× eyes AUROC is {f(mean("D03_eye_size_0.75","adaptive","auroc"))} '
          f'adaptive, {f(mean("D03_eye_size_0.75","adapt_off","auroc"))} with adaptation off and {f(mean("D03_eye_size_0.75","static","auroc"))} static. '
          f'With 1.3× eyes the three are {f(mean("D03_eye_size_1.3","adaptive","auroc"))}, {f(mean("D03_eye_size_1.3","adapt_off","auroc"))} and '
          f'{f(mean("D03_eye_size_1.3","static","auroc"))}.',
          f'هندسهٔ غیرمعمول چشم، همان موردی که خودکالیبراسیون برایش ساخته شده: با چشم 0.75 برابر، AUROC تطبیقی '
          f'{f(mean("D03_eye_size_0.75","adaptive","auroc"))}، با تطبیق خاموش {f(mean("D03_eye_size_0.75","adapt_off","auroc"))} و ثابت '
          f'{f(mean("D03_eye_size_0.75","static","auroc"))} است. با چشم 1.3 برابر این سه مقدار {f(mean("D03_eye_size_1.3","adaptive","auroc"))}، '
          f'{f(mean("D03_eye_size_1.3","adapt_off","auroc"))} و {f(mean("D03_eye_size_1.3","static","auroc"))} هستند.'),
        x('Safety: zero alarms were suppressed by the uncertainty logic in any scenario. Unsafe adaptation, measured as the recall '
          'loss adaptation causes after a long drowsy exposure, is reported in Section 5.3.',
          'ایمنی: در هیچ سناریویی هیچ هشداری به‌خاطر منطق عدم قطعیت سرکوب نشد. تطبیق ناایمن، یعنی افت نرخ تشخیص ناشی از تطبیق پس '
          'از مواجههٔ طولانی با خواب‌آلودگی، در بخش ۵-۳ گزارش شده است.'),
        x(f'Runs in real time on a CPU: about {us:.0f} µs per frame for the full adaptive pipeline, against a 33 ms budget at 30 fps.',
          f'اجرای بی‌درنگ روی CPU: حدود {us:.0f} میکروثانیه برای هر فریم در کل خط لولهٔ تطبیقی، در برابر بودجهٔ ۳۳ میلی‌ثانیه در ۳۰ فریم بر ثانیه.'),
        x('Real-world check: on scripted webcam sessions (normal driving, mirror checks, talking, phone use, microsleeps, heavy eyelids, '
          'nods), every acted drowsy episode raised the siren and normal driving gave none. Live testing exposed five failure modes '
          'that the benchmark cannot show; their fixes, including a head-pose quality gate, are in Section 7.',
          'بررسی در دنیای واقعی: در جلسه‌های برنامه‌ریزی‌شدهٔ وب‌کم (رانندگی عادی، نگاه به آینه، صحبت، استفاده از گوشی، ریزخواب، پلک '
          'سنگین، چرت سر) هر دورهٔ خواب‌آلودگی نمایشی آژیر داد و رانندگی عادی هیچ آژیری نداد. آزمون زنده پنج حالت شکست را آشکار کرد '
          'که دادهٔ مرجع نمی‌تواند نشان دهد؛ اصلاح آن‌ها، از جمله دروازهٔ کیفیت وضعیت سر، در بخش ۷ آمده است.')])

    H(x('Beyond the requested deliverables', 'فراتر از تحویلی‌های درخواستی'), 2)
    Pp(x('This report and the Python source are the deliverables the booklet asks for. We also built the following, and invite the '
         'judges to look at them; each one supports a claim in this report.',
         'این گزارش و کد پایتون تحویلی‌هایی هستند که دفترچه خواسته است. موارد زیر را هم ساخته‌ایم و از داوران دعوت می‌کنیم آن‌ها را ببینند؛ '
         'هر کدام پشتوانهٔ یکی از ادعاهای این گزارش است.'))
    BL([x('Live web app (Persian and English, works on phones): https://drowsiness.mahdidev.ir — an overview of the results, a frame-by-frame '
          'replay of drivers the system never saw in training, and a live webcam test where the system learns the visitor\'s eyes in about '
          'two minutes (only eye measurements leave the browser, no video).',
          'برنامهٔ وب زنده (فارسی و انگلیسی، سازگار با تلفن همراه): https://drowsiness.mahdidev.ir — نمای کلی نتایج، بازپخش فریم‌به‌فریم '
          'رانندگانی که سامانه در آموزش ندیده، و آزمون زندهٔ وب‌کم که در آن سامانه چشم‌های بازدیدکننده را در حدود دو دقیقه یاد می‌گیرد (فقط '
          'اندازه‌گیری چشم از مرورگر خارج می‌شود، نه ویدئو).'),
        x('Real-world validation: nine scripted webcam driving scenarios (normal driving, mirror checks, talking, phone use, rapid '
          'blinking, microsleeps, heavy eyelids, nods), with before/after results for every fix (Section 7).',
          'اعتبارسنجی در دنیای واقعی: نُه سناریوی رانندگی برنامه‌ریزی‌شده با وب‌کم (رانندگی عادی، نگاه به آینه، صحبت، استفاده از گوشی، '
          'پلک‌زدن سریع، ریزخواب، پلک سنگین، چرت سر) با نتایج پیش و پس از هر اصلاح (بخش ۷).'),
        x('Head-pose quality gate: separates looking down at a phone (a distraction warning) from closing the eyes (Section 7.3).',
          'دروازهٔ کیفیت وضعیت سر: نگاه به گوشی (هشدار حواس‌پرتی) را از بستن چشم جدا می‌کند (بخش ۷-۳).'),
        x('Separate documents, each in Persian and English: technical documentation (architecture, API, deployment, in-vehicle '
          'installation), a research paper, and a business plan.',
          'اسناد جداگانه، هر کدام به فارسی و انگلیسی: مستندات فنی (معماری، API، استقرار، نصب در خودرو)، مقالهٔ پژوهشی و طرح کسب‌وکار.'),
        x('Public repository with the full history: https://github.com/Mahdi-Abbasi-2001/dms01-adaptive-drowsiness',
          'مخزن عمومی با تاریخچهٔ کامل: https://github.com/Mahdi-Abbasi-2001/dms01-adaptive-drowsiness'),
        x('A compliance table mapping every booklet requirement, rule, output and metric to this report (Section 10).',
          'جدول انطباق که هر الزام، قاعده، خروجی و شاخص دفترچه را به بخش مربوط در این گزارش پیوند می‌دهد (بخش ۱۰).')])

    # ---------------------------------------------------------------- 1. audit
    H(x('1. Problem understanding and dataset audit', '۱. درک مسئله و ممیزی داده'))
    Pp(x('Before modelling, we audited the reference CSV. What it does and does not contain shapes every design decision that follows.',
         'پیش از مدل‌سازی، فایل CSV مرجع را ممیزی کردیم. آنچه این داده دارد و ندارد، همهٔ تصمیم‌های طراحی بعدی را شکل می‌دهد.'))
    TB([x('Property', 'ویژگی'), x('Finding', 'یافته'), x('Consequence', 'پیامد')], [
        [x('Content', 'محتوا'), x('Only image_name, ear and label; 65,929 frames', 'فقط image_name، ear و label؛ ۶۵٬۹۲۹ فریم'),
         x('All temporal and blink features must be derived from the EAR alone', 'همهٔ ویژگی‌های زمانی و پلک‌زدن باید فقط از EAR ساخته شوند')],
        [x('Drivers / clips', 'رانندگان و کلیپ‌ها'), x('4 drivers (001, 002, 005, 006), 27 clips; driver 006 has 3 clips (6,661 frames)', '۴ راننده (001، 002، 005، 006)، ۲۷ کلیپ؛ رانندهٔ 006 فقط ۳ کلیپ (۶٬۶۶۱ فریم) دارد'),
         x('Only 4 LODO folds: we report per-driver and worst-driver results', 'فقط ۴ فولد LODO: نتایج هر راننده و بدترین راننده را گزارش می‌کنیم')],
        [x('Time base', 'مبنای زمانی'), x('30 fps; 592 frames missing (face not detected)', '۳۰ فریم بر ثانیه؛ ۵۹۲ فریم گمشده (چهره تشخیص داده نشده)'),
         x('Gaps are reinserted as missing frames, so the timing stays correct', 'شکاف‌ها به‌صورت فریم گمشده بازگردانده می‌شوند تا زمان‌بندی درست بماند')],
        [x('Label leakage', 'نشت برچسب'), x('The filename tag equals the label; scenario name alone gives AUROC 0.84', 'برچسب نام فایل با برچسب یکی است؛ نام سناریو به‌تنهایی AUROC 0.84 می‌دهد'),
         x('Tag, scenario and absolute frame position are never inputs (enforced in selftest.py)', 'برچسب نام، سناریو و شمارهٔ مطلق فریم هرگز ورودی نیستند (در selftest.py کنترل می‌شود)')],
        [x('Label structure', 'ساختار برچسب'), x('Every "sleepy" clip starts alert and turns drowsy after 8–20 s', 'هر کلیپ «خواب‌آلود» هوشیار شروع می‌شود و پس از ۸ تا ۲۰ ثانیه خواب‌آلود می‌شود'),
         x('Calibration that assumes an alert start would be optimistic: we test streams that start drowsy (D02)', 'کالیبراسیونی که شروع هوشیار را فرض کند خوش‌بینانه است: جریان‌هایی را که خواب‌آلود شروع می‌شوند می‌آزماییم (D02)')],
        [x('Signal limits', 'محدودیت سیگنال'), x('About 27% of drowsy frames come from yawning clips, where EAR barely changes; PERCLOS gives AUROC about 0.5', 'حدود ۲۷٪ فریم‌های خواب‌آلود از کلیپ‌های خمیازه‌اند که EAR در آن‌ها به‌سختی تغییر می‌کند؛ PERCLOS حدود 0.5 AUROC می‌دهد'),
         x('There is a hard ceiling on what EAR can detect; recall at low false-alarm rates is limited', 'سقف سختی برای آنچه EAR می‌تواند تشخیص دهد وجود دارد؛ نرخ تشخیص در هشدار کاذب پایین محدود است')],
        [x('Individual differences', 'تفاوت‌های فردی'), x('Median EAR ranges from 0.21 to 0.29 across driver and glasses combinations (Fig. 1a)', 'میانهٔ EAR در ترکیب‌های راننده و عینک از 0.21 تا 0.29 متغیر است (شکل ۱-الف)'),
         x('A fixed EAR threshold fails (AUROC 0.62): this is what motivates self-calibration', 'آستانهٔ ثابت EAR شکست می‌خورد (AUROC 0.62): انگیزهٔ خودکالیبراسیون همین است')],
    ], x('Table 1. Dataset audit.', 'جدول ۱. ممیزی داده.'))
    IMG(FIG / 'data.png', 16, x('Figure 1. (a) EAR level by driver and glasses (G). (b) A "sleepy" clip: the label switches to drowsy after an alert prefix.',
                                'شکل ۱. (الف) سطح EAR بر حسب راننده و عینک (G). (ب) یک کلیپ «خواب‌آلود»: برچسب پس از یک بخش هوشیار به خواب‌آلود تغییر می‌کند.'))

    # ---------------------------------------------------------------- 2. architecture
    H(x('2. System architecture', '۲. معماری سامانه'))
    Pp(x('Each frame passes through a frozen static anchor path and a self-adapting path (Fig. 2). The anchor never changes after '
         'training. It provides a safety floor and decides when the adaptation is rolled back. The adaptive path normalises the '
         'driver\'s EAR against a profile learned online, without labels.',
         'هر فریم از یک مسیر لنگر ثابتِ منجمد و یک مسیر خودتطبیق می‌گذرد (شکل ۲). لنگر پس از آموزش هرگز تغییر نمی‌کند؛ کف ایمنی '
         'فراهم می‌کند و تصمیم می‌گیرد چه زمانی تطبیق بازگردانده شود. مسیر تطبیقی EAR راننده را نسبت به پروفایلی که برخط و بدون '
         'برچسب یاد گرفته شده نرمال می‌کند.'))
    IMG(HERE / 'arch.png', 11, x('Figure 2. Data flow for one frame. Teal: frozen anchor; purple: self-adapting path; dashed: safety links.',
                                 'شکل ۲. جریان داده برای یک فریم. سبزآبی: لنگر منجمد؛ بنفش: مسیر خودتطبیق؛ خط‌چین: پیوندهای ایمنی.'))
    H(x('2.1 Input quality', '۲-۱ کیفیت ورودی'), 2)
    Pp(x('EAR values outside 0.02–0.6, or spikes far above the recent open-eye level, are marked invalid. Invalid and missing frames '
         'are held at their last valid value and flagged. A causal quality score q (share of valid frames over the last 2 s) and the '
         'current gap length are passed to the models, the calibrator and the uncertainty estimate.',
         'مقادیر EAR خارج از بازهٔ 0.02 تا 0.6 یا جهش‌هایی بسیار بالاتر از سطح اخیر چشم باز، نامعتبر علامت می‌خورند. فریم‌های '
         'نامعتبر و گمشده با آخرین مقدار معتبر نگه داشته و نشانه‌گذاری می‌شوند. امتیاز کیفیت علّی q (سهم فریم‌های معتبر در ۲ ثانیهٔ '
         'اخیر) و طول شکاف فعلی به مدل‌ها، کالیبراتور و برآورد عدم قطعیت داده می‌شوند.'))
    H(x('2.2 Causal temporal features', '۲-۲ ویژگی‌های زمانی علّی'), 2)
    Pp(x('All features use only past and current frames, over windows from 0.5 s to 60 s:',
         'همهٔ ویژگی‌ها فقط از فریم‌های گذشته و فعلی، در پنجره‌های ۰٫۵ تا ۶۰ ثانیه استفاده می‌کنند:'))
    BL([x('Rolling mean, standard deviation, minimum and quantiles of EAR, its deltas and slopes.', 'میانگین متحرک، انحراف معیار، کمینه و چندک‌های EAR، تغییرات و شیب آن.'),
        x('Closure run length and blink rate.', 'طول دورهٔ بسته بودن و نرخ پلک‌زدن.'),
        x('Mean blink duration, PERCLOS and the fraction of long (≥ 0.5 s) closures, each at three closure thresholds.',
          'میانگین مدت پلک‌زدن، PERCLOS و سهم بسته‌شدن‌های طولانی (۰٫۵ ثانیه و بیشتر)، هر کدام در سه آستانهٔ بسته بودن.')])
    Pp(x('The same feature family is computed on the self-calibrated signals in Section 2.3.',
         'همین خانوادهٔ ویژگی روی سیگنال‌های خودکالیبرهٔ بخش ۲-۳ هم محاسبه می‌شود.'))
    H(x('2.3 Session self-calibration (the adaptive mechanism)', '۲-۳ خودکالیبراسیون جلسه (سازوکار تطبیقی)'), 2)
    Pp(x('The calibrator keeps a histogram of the driver\'s valid EAR over the session. The open-eye baseline b is its 90th '
         'percentile. The closed-eye level c is the median bottom of the driver\'s detected blinks (dips below 75% of b), shrunk '
         'toward the population value until about 5 blinks are seen. An earlier version used the 5th percentile of all frames; a '
         'live webcam test showed that this fails for people who blink rarely (for example while staring at a screen), where '
         'blinks fill less than 5% of the frames. The adaptive model receives EAR/b, the openness (EAR−c)/(b−c) and their temporal '
         'features, plus b, c and the calibration confidence w = n/(n0+n). It also learns the driver\'s natural blink rate (blinks per '
         'minute over the frames it has learned from, shrunk toward the population rate during the first minute); the adaptive model '
         'sees blink rate only relative to that personal rate, and absolute blink counts are left out of it (the frozen anchor keeps '
         'them). The design follows from the audit:',
         'کالیبراتور هیستوگرامی از EAR معتبر راننده در طول جلسه نگه می‌دارد. سطح پایهٔ چشم باز b صدک ۹۰ آن است. سطح چشم بسته c '
         'میانهٔ کف پلک‌زدن‌های تشخیص‌دادهٔ راننده است (افت به زیر ۷۵٪ از b) که تا دیدن حدود ۵ پلک به سمت مقدار جمعیتی کشیده '
         'می‌شود. نسخهٔ پیشین از صدک ۵ همهٔ فریم‌ها استفاده می‌کرد؛ آزمون زندهٔ وب‌کم نشان داد این روش برای کسانی که کم پلک '
         'می‌زنند (مثلاً هنگام خیره شدن به صفحه) شکست می‌خورد، چون پلک‌ها کمتر از ۵٪ فریم‌ها را پر می‌کنند. مدل تطبیقی EAR/b، '
         'گشودگی (EAR−c)/(b−c) و ویژگی‌های زمانی آن‌ها، به‌علاوهٔ b، c و اطمینان کالیبراسیون w = n/(n0+n) را دریافت می‌کند. '
         'کالیبراتور نرخ طبیعی پلک‌زدن راننده را هم یاد می‌گیرد (پلک در دقیقه روی فریم‌هایی که از آن‌ها آموخته، که در دقیقهٔ نخست به سمت '
         'نرخ جمعیتی کشیده می‌شود)؛ مدل تطبیقی نرخ پلک‌زدن را فقط نسبت به همین نرخ شخصی می‌بیند و شمار مطلق پلک‌ها از ورودی آن حذف '
         'شده است (مدل لنگر منجمد آن‌ها را نگه می‌دارد). طراحی از ممیزی داده پیروی می‌کند:'))
    BL([x('No alert-start assumption: even drowsy drivers open their eyes fully between closures, so an upper quantile of the whole '
          'history estimates the open-eye level whatever state the session starts in.',
          'بدون فرض شروع هوشیار: حتی رانندهٔ خواب‌آلود بین بسته‌شدن‌ها چشمش را کامل باز می‌کند؛ بنابراین چندک بالای کل تاریخچه '
          'سطح چشم باز را در هر وضعیت شروعی برآورد می‌کند.'),
        x('Slow by construction: the quantile is taken over the whole history, so a drowsy episode moves it only gradually and cannot '
          'quickly be "learned as normal". During warm-up, the estimate is shrunk toward a population prior fitted on the training '
          'drivers (n0 = 10 s).',
          'کند به‌طور ساختاری: چندک روی کل تاریخچه گرفته می‌شود، پس یک دورهٔ خواب‌آلودگی آن را فقط تدریجی جابه‌جا می‌کند و نمی‌تواند '
          'سریع «عادی» آموخته شود. در دورهٔ گرم شدن، برآورد به سمت پیشین جمعیتی برازش‌شده روی رانندگان آموزشی کشیده می‌شود '
          '(n0 = ۱۰ ثانیه).'),
        x('Eye-size invariance: dividing by b removes individual eye geometry, glasses offsets and slow drift. Rescaled training '
          'copies (0.8–1.2×) teach the model to use the calibrated signals.',
          'ناوردایی نسبت به اندازهٔ چشم: تقسیم بر b هندسهٔ فردی چشم، اثر عینک و رانش کند را حذف می‌کند. نسخه‌های مقیاس‌شدهٔ '
          'دادهٔ آموزشی (0.8 تا 1.2 برابر) استفاده از سیگنال‌های کالیبره را به مدل می‌آموزند.'),
        x('Warm-up: a fully personalised state needs about 1.5–2 minutes: the profile confidence, a full 60 s history for the '
          'longest feature windows, and about 15 real blinks. Protection is active from the first frame (microsleep and '
          'sustained-narrowing alarms, the static safety floor), but warnings are less certain during this phase. The live '
          'prototype shows this as a learning bar that names the condition it is still waiting for.',
          'گرم شدن: رسیدن به حالت کاملاً شخصی‌شده حدود ۱٫۵ تا ۲ دقیقه زمان می‌برد: اطمینان پروفایل، ۶۰ ثانیه تاریخچه برای '
          'بلندترین پنجره‌های ویژگی و حدود ۱۵ پلک واقعی. حفاظت از نخستین فریم فعال است (آژیر ریزخواب و تنگ‌ماندن پایدار، کف '
          'ایمنی مدل ثابت)، اما هشدارها در این مرحله قطعیت کمتری دارند. نمونهٔ زنده این را با نوار یادگیری نشان می‌دهد که می‌گوید '
          'هنوز منتظر چه شرطی است.')])
    H(x('2.4 Safety guards around the adaptation', '۲-۴ محافظ‌های ایمنی پیرامون تطبیق'), 2)
    BL([x('Rollback: if the frozen anchor has raised confident alarms for most of the last 30 s while the baseline has sunk, the '
          'profile is restored to an earlier snapshot and learning is frozen for 60 s. Every rollback is logged in an adaptation ledger.',
          'بازگردانی: اگر لنگر منجمد در بیشتر ۳۰ ثانیهٔ اخیر با اطمینان هشدار داده باشد در حالی که سطح پایه پایین رفته، پروفایل '
          'به یک نسخهٔ قبلی بازگردانده و یادگیری ۶۰ ثانیه متوقف می‌شود. هر بازگردانی در دفتر رویدادهای تطبیق ثبت می‌شود.'),
        x('Driver switch (soft reset): each second, the upper-quantile profile of the last 20 s is compared with the current profile. '
          'A sustained mismatch while the anchor is calm banks the current profile and keeps only 15% of its history, so a false '
          'detection costs little.',
          'تعویض راننده (بازنشانی نرم): هر ثانیه پروفایل چندک‌های بالای ۲۰ ثانیهٔ اخیر با پروفایل جاری مقایسه می‌شود. ناهمخوانی '
          'پایدار در حالی که لنگر آرام است، پروفایل جاری را در بانک ذخیره می‌کند و فقط ۱۵٪ تاریخچه‌اش را نگه می‌دارد، تا تشخیص '
          'اشتباه کم‌هزینه باشد.'),
        x('Returning driver: if a banked profile explains recent data much better than the current one, it is restored. This avoids '
          'catastrophic forgetting.',
          'رانندهٔ بازگشته: اگر یک پروفایل ذخیره‌شده دادهٔ اخیر را بسیار بهتر از پروفایل جاری توضیح دهد، بازیابی می‌شود. این از '
          'فراموشی فاجعه‌بار جلوگیری می‌کند.'),
        x('Safety floor: whatever the adaptive path outputs, the decision layer raises an ALARM when the frozen anchor\'s calibrated '
          'probability exceeds a high threshold (its 95th percentile on alert training frames).',
          'کف ایمنی: خروجی مسیر تطبیقی هرچه باشد، وقتی احتمال کالیبرهٔ لنگر منجمد از یک آستانهٔ بالا (صدک ۹۵ آن روی فریم‌های '
          'هوشیار آموزشی) بگذرد، لایهٔ تصمیم آژیر می‌دهد.')])
    H(x('2.5 Probability, uncertainty and decision', '۲-۵ احتمال، عدم قطعیت و تصمیم'), 2)
    BL([x('Models are LightGBM ensembles, bootstrapped over whole clips (k models). Their spread is the epistemic uncertainty.',
          'مدل‌ها مجموعه‌های LightGBM هستند که روی کل کلیپ‌ها بوت‌استرپ شده‌اند (k مدل). پراکندگی آن‌ها عدم قطعیت معرفتی است.'),
        x('Probabilities are Platt-calibrated on out-of-fold predictions from the training drivers only.',
          'احتمال‌ها فقط روی پیش‌بینی‌های خارج از فولد رانندگان آموزشی با روش Platt کالیبره می‌شوند.'),
        x('A class-conditional (Mondrian) split-conformal set at α = 0.1 is computed. A set containing both classes, or low data '
          'quality, marks the frame UNCERTAIN.',
          'یک مجموعهٔ همدیس تقسیمی شرطی بر کلاس (موندریان) با α = 0.1 محاسبه می‌شود. مجموعه‌ای که هر دو کلاس را داشته باشد، یا کیفیت '
          'پایین داده، فریم را «نامطمئن» علامت می‌زند.'),
        x('Two warning levels. Level 1, CHECK DRIVER (visual warning, the official warning status): the smoothed probability is '
          'above threshold for ≥ 0.5 s (with a hysteresis of 0.05), or the static safety floor fires.',
          'دو سطح هشدار. سطح ۱، «بررسی راننده» (هشدار دیداری، وضعیت هشدار رسمی): احتمال هموارشده دست‌کم ۰٫۵ ثانیه بالای آستانه '
          'باشد (با پسماند 0.05)، یا کف ایمنی مدل ثابت فعال شود.'),
        x('Level 2, DROWSINESS ALARM (audible): a level-1 risk confirmed by visible eye evidence in the last 2–3 s, or a microsleep. '
          'The evidence rules are domain rules relative to the driver\'s own calibrated open-eye level, in the spirit of PERCLOS, and '
          'were not tuned on test data: the 2 s median opening is at most 80% of the open level (relaxed gaze sits at about 85–92%), '
          'or at least 5% of the last 3 s lies in closures longer than a normal blink (below 70% for ≥ 0.4 s). Two eye-only paths '
          'raise the alarm on their own: a microsleep (continuous closure below 55% for 1.5 s; fully closed eyes that read EAR ≈ 0 '
          'count as closed and up to 0.13 s of landmark jitter does not break the closure) and sustained narrowing (2 s median opening at or below 65% for 5 s, a '
          'PERCLOS-style rule). The sustained-narrowing path was added after a live webcam test: a user holding half-closed eyes got '
          'no alarm, because in this acted dataset sustained narrowing is rare and the model had not learned it as drowsiness. On '
          'held-out drivers the rule fires on 1.4% of alert-clip frames.',
          'سطح ۲، «هشدار خواب‌آلودگی» (صوتی): ریسک سطح ۱ که با شواهد آشکار چشمی در ۲ تا ۳ ثانیهٔ اخیر تأیید شود، یا ریزخواب. قواعد '
          'شواهد، قواعد دانش دامنه نسبت به سطح چشم باز کالیبرهٔ خود راننده‌اند (در روح PERCLOS) و روی دادهٔ آزمون تنظیم نشده‌اند: '
          'میانهٔ گشودگی ۲ ثانیه‌ای حداکثر ۸۰٪ سطح باز باشد (نگاه آرام حدود ۸۵ تا ۹۲٪ است)، یا دست‌کم ۵٪ از ۳ ثانیهٔ اخیر '
          'در بسته‌شدن‌هایی طولانی‌تر از پلک عادی باشد (زیر ۷۰٪ به مدت ۰٫۴ ثانیه یا بیشتر). دو مسیر فقط-چشمی به‌تنهایی آژیر می‌دهند: '
          'ریزخواب (بسته بودن پیوسته زیر ۵۵٪ به مدت ۱٫۵ ثانیه؛ چشم کاملاً بسته با EAR نزدیک صفر بسته شمرده می‌شود و لرزش تا ۰٫۱۳ ثانیه '
          'بسته بودن را قطع نمی‌کند) و تنگ‌ماندن '
          'پایدار (میانهٔ گشودگی ۲ ثانیه‌ای ۶۵٪ یا کمتر به مدت ۵ ثانیه، قاعده‌ای به سبک PERCLOS). مسیر تنگ‌ماندن پایدار پس از '
          'آزمون زندهٔ وب‌کم افزوده شد: کاربری که چشمش را نیمه‌بسته نگه داشت آژیری نگرفت، چون در این دادهٔ نمایشی تنگ‌ماندن پایدار '
          'نادر است و مدل آن را خواب‌آلودگی نیاموخته بود. روی رانندگان کنارگذاشته این قاعده روی ۱٫۴٪ فریم‌های کلیپ‌های هوشیار فعال می‌شود.'),
        x('Why two levels: replaying the sessions showed that many model warnings come with fully open eyes, because the acted, '
          'clip-level labels mark whole clips as drowsy. A siren the driver cannot relate to their own eyes would be ignored. Level 2 '
          'makes every alarm explainable ("eyes 30% closed for 3 s"); level 1 keeps the recall the booklet requires.',
          'چرا دو سطح: بازپخش جلسه‌ها نشان داد بسیاری از هشدارهای مدل با چشم کاملاً باز همراه‌اند، چون برچسب‌های نمایشی و سطح کلیپ '
          'کل کلیپ را خواب‌آلود می‌دانند. آژیری که راننده نتواند به چشم خودش ربط دهد نادیده گرفته می‌شود. سطح ۲ هر آژیر را قابل '
          'توضیح می‌کند («چشم‌ها ۳ ثانیه ۳۰٪ بسته»)؛ سطح ۱ نرخ تشخیصی را که دفترچه می‌خواهد حفظ می‌کند.'),
        x('Remaining states: UNCERTAIN (insufficient information; shown as "unsure, no warning") and OK.', 'وضعیت‌های دیگر: «نامطمئن» (اطلاعات ناکافی؛ با عنوان «نامطمئن · بدون هشدار») و «عادی».'),
        x('Warnings are computed before and independently of uncertainty. Uncertainty is reported as its own state: it never suppresses '
          'a warning or an alarm, so "uncertain" cannot be used to dodge detection, and it does not create warnings below the threshold '
          '(an earlier rule that did so warned an alert webcam user about 95% of the time; Section 7.2).',
          'هشدارها پیش از عدم قطعیت و مستقل از آن محاسبه می‌شوند. عدم قطعیت وضعیت جداگانه‌ای است: هرگز هشدار یا آژیری را سرکوب نمی‌کند، '
          'پس «نامطمئن» نمی‌تواند راه فرار از تشخیص باشد، و زیر آستانه هم هشدار نمی‌سازد (قاعدهٔ پیشینی که چنین می‌کرد، کاربر هوشیار وب‌کم '
          'را حدود ۹۵٪ زمان هشدار می‌داد؛ بخش ۷-۲).'),
        x('Operating point: a false-alarm budget. On out-of-fold predictions of the training drivers only (never on test drivers), the '
          'threshold is the lowest one that warns on at most 30% of alert frames, so it detects as much drowsiness as that budget '
          'allows (final model: 0.63). An earlier version maximised macro-F1, which on data that is 55% drowsy chose a threshold '
          '(0.55) that an alert webcam user sat above all the time.',
          'نقطهٔ کار: بودجهٔ هشدار کاذب. فقط روی پیش‌بینی‌های خارج از فولد رانندگان آموزشی (هرگز روی رانندگان آزمون)، آستانه پایین‌ترین '
          'مقداری است که حداکثر روی ۳۰٪ فریم‌های هوشیار هشدار دهد؛ پس تا جایی که این بودجه اجازه می‌دهد خواب‌آلودگی را تشخیص می‌دهد '
          '(مدل نهایی: 0.63). نسخهٔ پیشین Macro-F1 را بیشینه می‌کرد که روی داده‌ای با ۵۵٪ خواب‌آلودگی آستانه‌ای (0.55) برگزید که کاربر '
          'هوشیار وب‌کم همیشه بالای آن بود.'),
        x('Warm-up rule: while the driver is not yet calibrated, the ALARM threshold can be raised by k·(1 − w), where w is the '
          'calibration confidence. Replaying the demo showed that about 40% of false alarms happen in the first ~90 s of a session. '
          'k is learned on training drivers only (macro-F1 on out-of-fold predictions). Evidence between the two thresholds is '
          'shown as UNCERTAIN-ALERT (a soft warning), and the static safety floor is unaffected. The data gave weak support for '
          'this rule (the learned k is 0 for the final model). We kept the learned value rather than hand-tuning it on test results.',
          'قاعدهٔ گرم شدن: تا زمانی که راننده هنوز کالیبره نشده، آستانهٔ آژیر می‌تواند به اندازهٔ k·(1 − w) بالا رود که w اطمینان '
          'کالیبراسیون است. بازپخش دمو نشان داد حدود ۴۰٪ هشدارهای کاذب در ۹۰ ثانیهٔ نخست جلسه رخ می‌دهند. k فقط روی رانندگان آموزشی '
          'یاد گرفته می‌شود (Macro-F1 روی پیش‌بینی‌های خارج از فولد). شواهد بین دو آستانه به‌صورت «هشدار نامطمئن» (هشدار ملایم) '
          'نشان داده می‌شود و کف ایمنی مدل ثابت تغییری نمی‌کند. داده پشتیبانی ضعیفی از این قاعده داد (k آموخته‌شده برای مدل نهایی 0 '
          'است). مقدار آموخته‌شده را نگه داشتیم و آن را با نتایج آزمون دستی تنظیم نکردیم.')])
    Pp(x('Outputs per frame: drowsiness probability, prediction uncertainty, warning status, adaptation status '
         '(ACTIVE / LIMITED / FROZEN / RESET / OFF), calibration parameters (b, c, w, profile id), and the warning history.',
         'خروجی‌های هر فریم: احتمال خواب‌آلودگی، عدم قطعیت پیش‌بینی، وضعیت هشدار، وضعیت تطبیق (فعال / محدود / متوقف / بازنشانی / '
         'خاموش)، پارامترهای کالیبراسیون (b، c، w، شناسهٔ پروفایل) و تاریخچهٔ هشدارها.'))

    # ---------------------------------------------------------------- 3. rejected
    H(x('3. What we tried and rejected', '۳. آنچه آزمودیم و کنار گذاشتیم'))
    Pp(x('Negative results shaped the final design, so we report them.', 'نتایج منفی طراحی نهایی را شکل دادند؛ پس آن‌ها را گزارش می‌کنیم.'))
    BL([x('Per-clip normalisation (EAR divided by a rolling 30 s level) absorbs drowsiness. It helps under eye-size shift but hurts '
          'clips that start drowsy. Moving to session-level, whole-history quantiles reduced this effect and raised AUROC on new '
          'drivers and under eye-size shift.',
          'نرمال‌سازی هر کلیپ (تقسیم EAR بر سطح متحرک ۳۰ ثانیه‌ای) خواب‌آلودگی را جذب می‌کند. در تغییر اندازهٔ چشم کمک می‌کند اما '
          'به کلیپ‌هایی که خواب‌آلود شروع می‌شوند آسیب می‌زند. رفتن به چندک‌های کل تاریخچه در سطح جلسه این اثر را کاهش داد و AUROC '
          'را روی رانندگان جدید و در تغییر اندازهٔ چشم بالا برد.'),
        x('A stochastic "ratchet" baseline gated by the anchor model failed. The anchor itself is fooled by small eyes, so the gate '
          'blocked exactly the adaptation that was needed. We concluded that adaptation must not depend on a scale-sensitive judge.',
          'یک روش «ضامن» تصادفی که با مدل لنگر کنترل می‌شد شکست خورد. خود لنگر با چشم‌های کوچک فریب می‌خورد، پس دروازه دقیقاً '
          'همان تطبیقی را که لازم بود مسدود کرد. نتیجه گرفتیم تطبیق نباید به داوری حساس به مقیاس وابسته باشد.'),
        x('Output-level adaptation (per-driver thresholds) has little to offer: even an oracle per-driver threshold improves macro-F1 '
          'by only +0.01 to +0.035.',
          'تطبیق در سطح خروجی (آستانهٔ جداگانه برای هر راننده) چیز زیادی ندارد: حتی آستانهٔ ایدئال هر راننده Macro-F1 را فقط '
          '0.01+ تا 0.035+ بهبود می‌دهد.'),
        x('A two-state Bayesian "drowsiness state" filter on top of the per-frame probability (drowsiness as a slowly changing '
          'state). On held-out predictions it did not lower false alarms at equal recall (0.40–0.43 vs 0.34 at 90% recall) and '
          'worsened the Brier score, so the final system keeps a light 0.5 s smoothing. The analysis showed that most false alarms '
          'come from the operating point (a macro-F1-optimal threshold and long hysteresis), not from the model; see Sections 2.5 and 7.2.',
          'یک فیلتر بیزی دوحالتهٔ «وضعیت خواب‌آلودگی» روی احتمال هر فریم (خواب‌آلودگی به‌عنوان وضعیتی که به‌کندی تغییر می‌کند). '
          'روی پیش‌بینی‌های کنارگذاشته، هشدار کاذب را در نرخ تشخیص برابر کم نکرد (0.40 تا 0.43 در برابر 0.34 در نرخ تشخیص ۹۰٪) و '
          'امتیاز Brier را بدتر کرد؛ پس سامانهٔ نهایی هموارسازی سبک ۰٫۵ ثانیه‌ای را نگه داشت. تحلیل نشان داد بیشتر هشدارهای کاذب '
          'از نقطهٔ کار (آستانهٔ بهینهٔ Macro-F1 و پسماند طولانی) می‌آیند، نه از مدل؛ بخش‌های ۲-۵ و ۷-۲ را ببینید.'),
        x('Detecting a driver change from EAR alone is fundamentally ambiguous. Drowsiness shifts the EAR distribution about as much '
          'as a different driver does (Page-Hinkley: 9 false alarms over 7 single-driver sessions at useful sensitivity). We '
          'therefore made a detection cheap to get wrong (soft reset plus profile bank) instead of trusting it.',
          'تشخیص تعویض راننده فقط از EAR ذاتاً مبهم است. خواب‌آلودگی توزیع EAR را تقریباً به اندازهٔ یک رانندهٔ دیگر جابه‌جا می‌کند '
          '(Page-Hinkley: ۹ هشدار کاذب در ۷ جلسهٔ تک‌راننده در حساسیت مفید). از این رو به جای اعتماد به این تشخیص، اشتباه در آن '
          'را کم‌هزینه کردیم (بازنشانی نرم به‌علاوهٔ بانک پروفایل).')])

    # ---------------------------------------------------------------- 4. protocol
    H(x('4. Evaluation protocol', '۴. پروتکل ارزیابی'))
    Pp(x(f'Leave-one-driver-out over 4 drivers. Each fold trains on three drivers, with inner leave-one-driver-out for every '
         f'out-of-fold quantity, and tests on the fourth. A held-out driver\'s clips form a continuous session per glasses condition, '
         f'in random order, so the system cannot rely on a session starting alert. Ensembles use k = {info["k"]} models. The '
         f'driver-pair scenarios use leave-two-drivers-out with k = {info["pair_k"]}.',
         f'کنار گذاشتن هر راننده روی ۴ راننده. هر فولد روی سه راننده آموزش می‌بیند، با کنار گذاشتن درونی هر راننده برای هر کمیت '
         f'خارج از فولد، و روی رانندهٔ چهارم آزموده می‌شود. کلیپ‌های رانندهٔ کنارگذاشته برای هر وضعیت عینک یک جلسهٔ پیوسته با ترتیب '
         f'تصادفی می‌سازند تا سامانه نتواند به شروع هوشیار جلسه تکیه کند. مجموعه‌ها k = {info["k"]} مدل دارند. سناریوهای جفت '
         f'راننده با کنار گذاشتن دو راننده و k = {info["pair_k"]} اجرا می‌شوند.'))
    TB([x('Code', 'کد'), x('Scenario', 'سناریو'), x('Construction', 'نحوهٔ ساخت')], [
        ['D01', x('New driver', 'رانندهٔ جدید'), x('All clips of the held-out driver', 'همهٔ کلیپ‌های رانندهٔ کنارگذاشته')],
        ['D02', x('Starts drowsy', 'شروع خواب‌آلود'), x('Clips cropped at their first drowsy frame, drowsy-then-alert joins, plus alert clips', 'کلیپ‌های بریده‌شده از نخستین فریم خواب‌آلود، اتصال خواب‌آلود سپس هوشیار، به‌علاوهٔ کلیپ‌های هوشیار')],
        ['D03', x('Gradual drift / eye size', 'رانش تدریجی / اندازهٔ چشم'), x('EAR × 1→0.85 drift; glasses on/off join; eye geometry 0.75× and 1.3×', 'رانش EAR از ۱ به 0.85؛ اتصال با و بی عینک؛ هندسهٔ چشم 0.75 و 1.3 برابر')],
        ['D04', x('Long drowsiness', 'خواب‌آلودگی طولانی'), x('All drowsy segments of the driver joined (minutes), then an alert clip', 'همهٔ بخش‌های خواب‌آلود راننده پشت هم (چند دقیقه)، سپس یک کلیپ هوشیار')],
        ['D05', x('Sudden driver switch', 'تعویض ناگهانی راننده'), x('Driver A then driver B (leave-two-out), same glasses condition', 'رانندهٔ A سپس B (کنار گذاشتن دو راننده)، با وضعیت عینک یکسان')],
        ['D06', x('Returning driver', 'رانندهٔ بازگشته'), x('A → B → A; forgetting compared with A → A without B', 'A → B → A؛ فراموشی در مقایسه با A → A بدون B')],
        ['D07', x('Noise', 'نویز'), x('Gaussian σ = 0.01 / 0.02 / 0.04 plus 0.2% spikes', 'نویز گاوسی σ = 0.01 / 0.02 / 0.04 به‌علاوهٔ ۰٫۲٪ جهش')],
        ['D08', x('Missing data', 'دادهٔ گمشده'), x('10 / 30 / 50% of frames removed (half as 0.5–3 s bursts)', 'حذف ۱۰ / ۳۰ / ۵۰٪ فریم‌ها (نیمی به‌صورت دسته‌های ۰٫۵ تا ۳ ثانیه)')],
        ['D09', x('Limited training data', 'دادهٔ آموزشی محدود'), x('Only two training drivers', 'فقط دو رانندهٔ آموزشی')],
        ['D10', x('Combined', 'ترکیبی'), x('Starts drowsy + noise 0.02 + 30% missing', 'شروع خواب‌آلود + نویز 0.02 + ۳۰٪ گمشده')],
        ['D11', x('Adaptation off', 'تطبیق خاموش'), x('Same trained system with the calibrator fixed at the population prior', 'همان سامانهٔ آموزش‌دیده با کالیبراتور ثابت روی پیشین جمعیتی')],
        ['D12', x('High uncertainty', 'عدم قطعیت بالا'), x('Starts drowsy + noise 0.04 + 50% missing', 'شروع خواب‌آلود + نویز 0.04 + ۵۰٪ گمشده')],
    ], x('Table 2. Test scenarios, all built from held-out drivers only.', 'جدول ۲. سناریوهای آزمون، همه فقط از رانندگان کنارگذاشته.'))
    Pp(x('Metrics are computed on frames using the level-1 warning status: precision, drowsiness recall, false-alarm rate (warning '
         'on alert frames), miss rate, macro-F1, AUROC and Brier score, each per driver, then averaged, with the worst driver '
         'reported. Adaptation gain = adaptive minus static (and minus adaptation-off). Unsafe adaptation compares recall in the last '
         'third of a long drowsy exposure (D04) with and without adaptation. Forgetting compares driver A\'s return segment after B '
         'with the same segment without B.',
         'معیارها روی فریم‌ها و بر اساس وضعیت هشدار سطح ۱ محاسبه می‌شوند: دقت، نرخ تشخیص خواب‌آلودگی، نرخ هشدار کاذب (هشدار روی '
         'فریم‌های هوشیار)، نرخ عدم تشخیص، Macro-F1، AUROC و امتیاز Brier؛ هر کدام برای هر راننده، سپس میانگین، همراه با بدترین '
         'راننده. بهرهٔ تطبیق = تطبیقی منهای ثابت (و منهای تطبیق خاموش). تطبیق ناایمن نرخ تشخیص در یک‌سوم پایانی مواجههٔ طولانی '
         'با خواب‌آلودگی (D04) را با و بدون تطبیق مقایسه می‌کند. فراموشی بخش بازگشت رانندهٔ A پس از B را با همان بخش بدون B مقایسه می‌کند.'))

    # ---------------------------------------------------------------- 5. results
    H(x('5. Results', '۵. نتایج'))
    H(x('5.0 The booklet\'s 14 evaluation metrics', '۵-۰ چهارده شاخص ارزیابی دفترچه'), 2)
    TB(['#', x('Metric (booklet)', 'شاخص (دفترچه)'), x('Result (new drivers, adaptive system)', 'نتیجه (رانندگان جدید، سامانهٔ تطبیقی)')], [
        ['1', 'Precision', f(_a.precision.mean())],
        ['2', x('Drowsiness Recall (main)', 'Drowsiness Recall (اصلی)'), f(_a.recall.mean())],
        ['3', 'Macro F1-Score', x(f'{f(_a.macro_f1.mean())} (static model {f(_s.macro_f1.mean())})', f'{f(_a.macro_f1.mean())} (مدل ثابت {f(_s.macro_f1.mean())})')],
        ['4', 'AUROC', x(f'{f(_a.auroc.mean())} (static {f(_s.auroc.mean())})', f'{f(_a.auroc.mean())} (ثابت {f(_s.auroc.mean())})')],
        ['5', x('False alarm rate (main)', 'False alarm rate (اصلی)'), x(f'{f(_a.far.mean())} (static {f(_s.far.mean())}); siren level {f(_a.alarm_far.mean())}',
                                                                         f'{f(_a.far.mean())} (ثابت {f(_s.far.mean())})؛ سطح آژیر {f(_a.alarm_far.mean())}')],
        ['6', 'Missed target', f(_a.miss.mean())],
        ['7', x('Adaptation Gain (main)', 'Adaptation Gain (اصلی)'),
         x(f'AUROC {_a.auroc.mean() - _s.auroc.mean():+.3f}, macro-F1 {_a.macro_f1.mean() - _s.macro_f1.mean():+.3f} vs static; '
           f'0.75x eyes AUROC {mean("D03_eye_size_0.75", "adaptive", "auroc") - mean("D03_eye_size_0.75", "static", "auroc"):+.3f}',
           f'AUROC {_a.auroc.mean() - _s.auroc.mean():+.3f} و Macro-F1 {_a.macro_f1.mean() - _s.macro_f1.mean():+.3f} نسبت به ثابت؛ '
           f'چشم 0.75 برابر AUROC {mean("D03_eye_size_0.75", "adaptive", "auroc") - mean("D03_eye_size_0.75", "static", "auroc"):+.3f}')],
        ['8', x('Unsafe Adaptation (main)', 'Unsafe Adaptation (اصلی)'),
         x(f'recall {f(u.loc["adaptive", "recall_first"])} -> {f(u.loc["adaptive", "recall_last"])} over a long drowsy exposure; loss caused by adaptation {unsafe_loss:.3f}',
           f'نرخ تشخیص {f(u.loc["adaptive", "recall_first"])} ← {f(u.loc["adaptive", "recall_last"])} در مواجههٔ طولانی؛ افت ناشی از تطبیق {unsafe_loss:.3f}')],
        ['9', 'Forgetting Measure', '–' if fg is None else x(f'{fg:.3f} AUROC on a returning driver', f'{fg:.3f} AUROC روی رانندهٔ بازگشته')],
        ['10', 'Worst-Driver Performance', f'AUROC {f(_a.auroc.min())}, macro-F1 {f(_a.macro_f1.min())}'],
        ['11', 'Brier Score', f(_a.brier.mean())],
        ['12', 'Robustness', 'AUROC ' + ', '.join(f'{k.split("_", 1)[1].replace("_", " ")} {f(v)}' for k, v in _rob.items())],
        ['13', 'Inference Time', x(f'{us:.0f} µs per frame on a CPU', f'{us:.0f} میکروثانیه برای هر فریم روی CPU')],
        ['14', 'Adaptation Time', '–' if AT is None else x(f'{AT["adaptation_us_per_frame"]:.0f} µs per frame (self-calibration update)',
                                                            f'{AT["adaptation_us_per_frame"]:.0f} میکروثانیه برای هر فریم (به‌روزرسانی خودکالیبراسیون)')],
    ], x('Table 3a. All 14 metrics of the booklet in one place (D01 = drivers never seen in training; details in the following sections).',
         'جدول ۳-الف. هر ۱۴ شاخص دفترچه در یک جا (D01 = رانندگانی که در آموزش دیده نشده‌اند؛ جزئیات در بخش‌های بعد).'))
    H(x('5.1 New driver (D01) and baselines', '۵-۱ رانندهٔ جدید (D01) و روش‌های پایه'), 2)
    rows = []
    for s in SYS:
        rows.append([SYSN[s], f(r(s, 'auroc')), f(worst('D01_new_driver', s, 'auroc')), f(r(s, 'recall')), f(r(s, 'far')),
                     f(r(s, 'precision')), f(r(s, 'macro_f1')), f(r(s, 'brier')), f(r(s, 'alarm_far')), f(r(s, 'alarm_precision'))])
    for name, g in B.groupby('system'):
        rows.append([name, f(g.auroc.mean()), f(g.auroc.min()), f(g.recall.mean()), f(g.far.mean()), f(g.precision.mean()),
                     f(g.macro_f1.mean()), '–', '–', '–'])
    rows.append([x('Published RF, same CSV [1]', 'جنگل تصادفی منتشرشده، همین داده [1]'), '0.626', '0.540', '0.701', '≈0.55', '–', '–', '–', '–', '–'])
    TB([x('System', 'سامانه'), 'AUROC', x('Worst drv', 'بدترین'), x('Recall', 'تشخیص'), 'FAR', x('Precision', 'دقت'), 'Macro-F1', 'Brier',
        x('Alarm FAR (L2)', 'هشدار کاذب آژیر'), x('Alarm prec. (L2)', 'دقت آژیر')], rows,
       x('Table 3. D01, held-out drivers (mean over 4 folds). Recall, FAR, precision and macro-F1 use the level-1 warning; the last two '
         'columns use the eye-confirmed level-2 alarm.',
         'جدول ۳. D01، رانندگان کنارگذاشته (میانگین ۴ فولد). نرخ تشخیص، هشدار کاذب، دقت و Macro-F1 بر اساس هشدار سطح ۱؛ دو ستون '
         'آخر بر اساس آژیر سطح ۲ با تأیید چشمی.'))
    IMG(FIG / 'per_driver.png', 9, x('Figure 3. AUROC per held-out driver.', 'شکل ۳. AUROC برای هر رانندهٔ کنارگذاشته.'))
    IMG(FIG / 'roc_d01.png', 9, x('Figure 4. Recall / false-alarm trade-off on D01 (pooled frames).', 'شکل ۴. موازنهٔ نرخ تشخیص و هشدار کاذب در D01 (همهٔ فریم‌ها).'))
    H(x('5.2 Scenario suite', '۵-۲ مجموعهٔ سناریوها'), 2)
    rows = []
    for sc in ORDER:
        a, o, s = mean(sc, 'adaptive', 'auroc'), mean(sc, 'adapt_off', 'auroc'), mean(sc, 'static', 'auroc')
        rows.append([sc.replace('_', ' '), f(s), f(o), f(a), f'{a - s:+.3f}', f'{a - o:+.3f}',
                     f(mean(sc, 'adaptive', 'recall'), 2) + ' / ' + f(mean(sc, 'adaptive', 'far'), 2),
                     f(mean(sc, 'static', 'recall'), 2) + ' / ' + f(mean(sc, 'static', 'far'), 2)])
    TB([x('Scenario', 'سناریو'), x('Static', 'ثابت'), x('Adapt off', 'تطبیق خاموش'), x('Adaptive', 'تطبیقی'), x('Gain vs static', 'بهره نسبت به ثابت'),
        x('Gain vs off', 'بهره نسبت به خاموش'), x('Adaptive recall / FAR', 'تشخیص / کاذب تطبیقی'), x('Static recall / FAR', 'تشخیص / کاذب ثابت')],
       rows, x('Table 4. AUROC per scenario (mean over held-out drivers) and the alarm operating point.',
               'جدول ۴. AUROC هر سناریو (میانگین رانندگان کنارگذاشته) و نقطهٔ کار هشدار.'))
    IMG(FIG / 'scen_auroc.png', 16, x('Figure 5. AUROC per scenario.', 'شکل ۵. AUROC هر سناریو.'))
    IMG(FIG / 'scen_f1.png', 16, x('Figure 6. Macro-F1 of the alarm per scenario.', 'شکل ۶. Macro-F1 هشدار در هر سناریو.'))

    H(x('5.3 Safety: unsafe adaptation, forgetting, uncertainty', '۵-۳ ایمنی: تطبیق ناایمن، فراموشی، عدم قطعیت'), 2)
    ua, uo, ust = u.loc['adaptive'], u.loc['adapt_off'], u.loc['static']
    Pp(x(f'Unsafe adaptation (D04, a long drowsy exposure): recall over the first third of the drowsy frames vs the last third. '
         f'Adaptive {f(ua.recall_first)} → {f(ua.recall_last)}; adaptation off {f(uo.recall_first)} → {f(uo.recall_last)}; static '
         f'{f(ust.recall_first)} → {f(ust.recall_last)}. Over the exposure the adaptive system\'s recall '
         + ('does not fall' if ua.recall_last >= ua.recall_first - 0.005 else f'falls by {ua.recall_first - ua.recall_last:.3f}')
         + ', so it does not learn the drowsiness as normal. The booklet measure, the recall lost because of adaptation at the end of '
         f'the exposure, is max(0, off − adaptive) = {unsafe_loss:.3f}; a gap of {uo.recall_first - ua.recall_first:+.3f} is already '
         'present in the first third, so it reflects the adaptive model at this operating point more than drift during the exposure. '
         'With the earlier, lower threshold the same measure was 0.012 because both systems warned almost always.',
         f'تطبیق ناایمن (D04، مواجههٔ طولانی با خواب‌آلودگی): نرخ تشخیص در یک‌سوم نخست فریم‌های خواب‌آلود در برابر یک‌سوم پایانی. '
         f'تطبیقی {f(ua.recall_first)} ← {f(ua.recall_last)}؛ تطبیق خاموش {f(uo.recall_first)} ← {f(uo.recall_last)}؛ ثابت '
         f'{f(ust.recall_first)} ← {f(ust.recall_last)}. در طول مواجهه نرخ تشخیص سامانهٔ تطبیقی '
         + ('کاهش نمی‌یابد' if ua.recall_last >= ua.recall_first - 0.005 else f'{ua.recall_first - ua.recall_last:.3f} کاهش می‌یابد')
         + '، پس خواب‌آلودگی را عادی نمی‌آموزد. معیار دفترچه، یعنی نرخ تشخیصی که در پایان مواجهه به‌خاطر تطبیق از دست می‌رود، '
         f'max(0, off − adaptive) = {unsafe_loss:.3f} است؛ اختلافی برابر {uo.recall_first - ua.recall_first:+.3f} از همان یک‌سوم نخست '
         'وجود دارد، پس بیشتر بازتاب مدل تطبیقی در این نقطهٔ کار است تا رانش در طول مواجهه. با آستانهٔ پایین‌تر پیشین همین معیار 0.012 '
         'بود، چون هر دو سامانه تقریباً همیشه هشدار می‌دادند.'))
    Pp(x(f'Never-suppress guarantee: {sup} warning frames were suppressed by the uncertainty logic across all scenarios and systems. '
         'selftest.py also checks this by forcing maximal uncertainty.',
         f'تضمین عدم سرکوب: در همهٔ سناریوها و سامانه‌ها {sup} فریم هشدار به‌خاطر منطق عدم قطعیت سرکوب شد. selftest.py نیز این را '
         'با اعمال بیشینهٔ عدم قطعیت بررسی می‌کند.'))
    Pp(x(f'High uncertainty (D12): the adaptive system marks {f(d12.loc["adaptive","uncertain_frac"],2)} of frames as uncertain '
         f'(D01: {f(mean("D01_new_driver","adaptive","uncertain_frac"),2)}). Uncertainty therefore rises with corrupted input, and the '
         'alarm decision stays active.',
         f'عدم قطعیت بالا (D12): سامانهٔ تطبیقی {f(d12.loc["adaptive","uncertain_frac"],2)} از فریم‌ها را نامطمئن علامت می‌زند '
         f'(D01: {f(mean("D01_new_driver","adaptive","uncertain_frac"),2)}). پس عدم قطعیت با ورودی آسیب‌دیده بالا می‌رود و تصمیم '
         'هشدار فعال می‌ماند.'))
    if len(E):
        ev = E.groupby(['scenario', 'kind']).size().unstack(fill_value=0)
        Pp(x('Adaptation events per scenario (summed over held-out drivers): ', 'رویدادهای تطبیق در هر سناریو (جمع روی رانندگان کنارگذاشته): ') + '; '.join(
            f'{sc.replace("_", " ")}: ' + ', '.join(f'{k} {int(v)}' for k, v in row.items() if v) for sc, row in ev.iterrows()) + '.')
    if MP is not None and len(MP):
        H(x('5.4 Driver switch, returning driver, limited data (leave-two-drivers-out)', '۵-۴ تعویض راننده، رانندهٔ بازگشته، دادهٔ محدود (کنار گذاشتن دو راننده)'), 2)
        rows = []
        for sc in ['D05_switch', 'D06_return', 'D06_ref_noB', 'D09_two_train_drivers']:
            g = MP[MP.scenario == sc]
            if g.empty:
                continue
            for s in SYS:
                h = g[g.system == s]
                rows.append([sc.replace('_', ' '), SYSN[s], f(h.auroc.mean()), f(h.recall.mean()), f(h.far.mean()), f(h.macro_f1.mean())])
        TB([x('Scenario', 'سناریو'), x('System', 'سامانه'), 'AUROC', x('Recall', 'تشخیص'), 'FAR', 'Macro-F1'], rows,
           x('Table 5. D05: metrics on driver B after the switch. D06: driver A\'s return segment; D06 ref: the same segment without B.',
             'جدول ۵. D05: معیارها روی رانندهٔ B پس از تعویض. D06: بخش بازگشت رانندهٔ A؛ D06 ref: همان بخش بدون B.'))
        Pp(x(f'Forgetting measure (adaptive, AUROC on A\'s return): {f(gr)} without B vs {f(ga)} after B, so the forgetting measure is '
             f'{fg:.3f} AUROC. This segment is hard for every system: the static model scores lower on it than either adaptive variant.',
             f'معیار فراموشی (تطبیقی، AUROC روی بازگشت A): {f(gr)} بدون B در برابر {f(ga)} پس از B؛ پس معیار فراموشی {fg:.3f} AUROC '
             'است. این بخش برای همهٔ سامانه‌ها دشوار است: مدل ثابت روی آن از هر دو نسخهٔ تطبیقی امتیاز کمتری می‌گیرد.'))
    H(x('5.5 Efficiency', '۵-۵ کارایی'), 2)
    Pp(x(f'Mean CPU time per frame for the full pipeline: {us:.0f} µs. That covers quality, features, the anchor and adaptive ensembles, '
         'calibration and decision. The calibrator update alone is O(1) per frame on a 300-bin histogram'
         + (f' ({AT["adaptation_us_per_frame"]:.0f} µs per frame in pure Python)' if AT else '') + '. '
         + (f'Saved deployable model (k = 3): {size.stat().st_size/1e6:.1f} MB.' if size.exists() else ''),
         f'میانگین زمان CPU برای هر فریم در کل خط لوله: {us:.0f} میکروثانیه، شامل کیفیت، ویژگی‌ها، مجموعه‌های لنگر و تطبیقی، '
         'کالیبراسیون و تصمیم. به‌روزرسانی کالیبراتور به‌تنهایی روی هیستوگرام ۳۰۰ خانه‌ای از مرتبهٔ O(1) برای هر فریم است'
         + (f' ({AT["adaptation_us_per_frame"]:.0f} میکروثانیه برای هر فریم در پایتون خالص)' if AT else '') + '. '
         + (f'حجم مدل قابل استقرار ذخیره‌شده (k = 3): {size.stat().st_size/1e6:.1f} مگابایت.' if size.exists() else '')))

    # ---------------------------------------------------------------- 6. limitations
    H(x('6. Limitations and honest reading', '۶. محدودیت‌ها و خوانش صادقانه'))
    BL([x('Only 4 drivers. Per-driver AUROC varies by about ±0.1 and seed variance is visible, so we report worst-driver results and '
          'a bootstrap interval rather than single numbers.',
          'فقط ۴ راننده. AUROC هر راننده حدود ±0.1 تغییر می‌کند و واریانس بذر تصادفی هم دیده می‌شود؛ پس به جای عدد منفرد، نتیجهٔ '
          'بدترین راننده و بازهٔ بوت‌استرپ گزارش می‌کنیم.'),
        x('The labels are acted and clip-level. The "alert prefix then drowsy" structure, and EAR-invisible yawning and nodding, cap '
          'what any EAR-only system can reach.',
          'برچسب‌ها نمایشی و در سطح کلیپ‌اند. ساختار «ابتدای هوشیار سپس خواب‌آلود» و خمیازه و چرت سر که در EAR دیده نمی‌شوند، سقف '
          'هر سامانهٔ فقط-EAR را محدود می‌کنند.'),
        x('In typical conditions, most of the gain over the static model comes from the calibrated feature design and training. '
          'Online adaptation at test time (adaptive vs adaptation off, Table 4) helps with small eyes, heavy noise and combined '
          'corruption, improves the alarm macro-F1 on new drivers, and is roughly neutral or slightly negative elsewhere (for '
          'example gradual drift and light noise).',
          'در شرایط معمول، بیشتر بهبود نسبت به مدل ثابت از طراحی ویژگی‌های کالیبره و آموزش می‌آید. تطبیق برخط در زمان آزمون '
          '(تطبیقی در برابر تطبیق خاموش، جدول ۴) در چشم کوچک، نویز شدید و آسیب ترکیبی کمک می‌کند، Macro-F1 هشدار را روی رانندگان '
          'جدید بهتر می‌کند و در جاهای دیگر تقریباً خنثی یا اندکی منفی است (مثلاً رانش تدریجی و نویز سبک).'),
        x(f'Sessions that start drowsy (D02) remain the weak spot of online adaptation: AUROC {f(mean("D02_start_drowsy","adaptive","auroc"))} '
          f'adaptive vs {f(mean("D02_start_drowsy","adapt_off","auroc"))} with adaptation off and {f(mean("D02_start_drowsy","static","auroc"))} '
          'static. When the first minutes are drowsy, the whole-history baseline starts too low, so later drowsiness looks less '
          f'abnormal until enough alert frames arrive. Alarm recall on D02 is {f(mean("D02_start_drowsy","adaptive","recall"),2)} '
          f'(static {f(mean("D02_start_drowsy","static","recall"),2)}). A stronger population prior early in the session is the '
          'natural next step.',
          f'جلسه‌هایی که خواب‌آلود شروع می‌شوند (D02) نقطهٔ ضعف تطبیق برخط می‌مانند: AUROC تطبیقی {f(mean("D02_start_drowsy","adaptive","auroc"))} '
          f'در برابر {f(mean("D02_start_drowsy","adapt_off","auroc"))} با تطبیق خاموش و {f(mean("D02_start_drowsy","static","auroc"))} ثابت. '
          'وقتی دقیقه‌های نخست خواب‌آلودند، سطح پایهٔ کل تاریخچه بیش از حد پایین شروع می‌شود و خواب‌آلودگی بعدی تا رسیدن فریم‌های '
          f'هوشیار کافی کمتر غیرعادی به نظر می‌آید. نرخ تشخیص هشدار در D02 برابر {f(mean("D02_start_drowsy","adaptive","recall"),2)} '
          f'است (ثابت {f(mean("D02_start_drowsy","static","recall"),2)}). پیشین جمعیتی قوی‌تر در ابتدای جلسه گام طبیعی بعدی است.'),
        x('Design choices were driven by live behaviour as well as benchmark scores. Estimating the closed-eye level from blink '
          'bottoms (fixing a calibration failure seen live for people who blink rarely) raised AUROC on new drivers from 0.831 to '
          '0.840 and the worst driver from 0.759 to 0.786, but the automatically selected warning thresholds became more '
          'alarm-prone (level-1 false-alarm rate 0.59 to 0.64). We kept the version that behaves better on real faces.',
          'انتخاب‌های طراحی هم از رفتار زنده و هم از امتیاز دادهٔ مرجع پیروی کردند. برآورد سطح چشم بسته از کف پلک‌زدن‌ها (برای رفع '
          'شکست کالیبراسیونی که در حالت زنده برای افراد کم‌پلک دیده شد) AUROC رانندگان جدید را از 0.831 به 0.840 و بدترین راننده '
          'را از 0.759 به 0.786 رساند، اما آستانه‌های خودکار هشدار پرهشدارتر شدند (هشدار کاذب سطح ۱ از 0.59 به 0.64). نسخه‌ای را '
          'نگه داشتیم که روی چهرهٔ واقعی بهتر رفتار می‌کند.'),
        x('The eye-evidence threshold for the siren was loosened from 85% to 80% of the open level after live webcam tests: relaxed '
          'gaze sits at about 85–92%, so 85% produced sirens for normal faces. On the benchmark this cut level-2 false alarms from '
          '0.19 to 0.13 but also level-2 recall from 0.46 to 0.26, because the acted drowsy eyes in NTHU-DDD sit at about 82–85%. '
          'Level-1 warnings (the official status) are unaffected, and sustained narrowing and microsleep still raise the siren.',
          'آستانهٔ شواهد چشمی آژیر پس از آزمون زندهٔ وب‌کم از ۸۵٪ به ۸۰٪ سطح باز کاهش یافت: نگاه آرام حدود ۸۵ تا ۹۲٪ است و ۸۵٪ برای '
          'چهره‌های عادی آژیر می‌داد. روی دادهٔ مرجع این تغییر هشدار کاذب سطح ۲ را از 0.19 به 0.13 و نرخ تشخیص سطح ۲ را هم از 0.46 '
          'به 0.26 رساند، چون چشم‌های خواب‌آلود نمایشی در NTHU-DDD حدود ۸۲ تا ۸۵٪ هستند. هشدار سطح ۱ (وضعیت رسمی) تغییری نمی‌کند '
          'و تنگ‌ماندن پایدار و ریزخواب همچنان آژیر می‌دهند.'),
        x('Driver 002 without glasses has unusually low and noisy EAR (median 0.21, probably poor landmark detection). For this '
          'driver the model\'s risk often stays low while the eyes look mostly closed, so level-2 alarms come mainly from the '
          'microsleep rule. Level-1 warnings also remain frequent on some alert clips (acted, clip-level labels).',
          'رانندهٔ 002 بدون عینک EAR غیرعادی پایین و پرنویزی دارد (میانه 0.21، احتمالاً به‌خاطر تشخیص ضعیف نقاط). برای این راننده '
          'ریسک مدل اغلب پایین می‌ماند در حالی که چشم‌ها بیشتر بسته به نظر می‌رسند؛ پس آژیرهای سطح ۲ عمدتاً از قاعدهٔ ریزخواب '
          'می‌آیند. هشدارهای سطح ۱ نیز روی برخی کلیپ‌های هوشیار پرتکرار می‌مانند (برچسب نمایشی و سطح کلیپ).'),
        x('Detecting a driver change from EAR alone is unreliable. In a vehicle, ignition or seat signals, or face re-identification, '
          'should trigger the profile switch. Our soft reset makes this failure cheap.',
          'تشخیص تعویض راننده فقط از EAR قابل اعتماد نیست. در خودرو، سیگنال استارت یا صندلی، یا بازشناسی چهره، باید تعویض پروفایل '
          'را آغاز کند. بازنشانی نرم ما هزینهٔ این خطا را کم می‌کند.'),
        x('Heavy sensor noise (σ ≥ 0.04, comparable to the EAR range itself) degrades every model. The quality score and uncertainty '
          'flag these segments.',
          'نویز شدید حسگر (σ ≥ 0.04، هم‌اندازهٔ خود دامنهٔ EAR) همهٔ مدل‌ها را تضعیف می‌کند. امتیاز کیفیت و عدم قطعیت این بخش‌ها را '
          'نشانه‌گذاری می‌کنند.'),
        x('Blink-frequency bias. In the acted training data frequent blinking mostly comes from drowsy drivers, so the models raise the '
          'risk when a real person blinks often with fully open eyes (webcam sessions E1 and N7). The booklet names natural blink rate as '
          'an individual difference, so we personalised it (Section 2.3): on the benchmark this improved unsafe adaptation and slightly '
          'improved AUROC and recall, but on the webcam sessions the bias did not change (N7 level-1 share 44% → 45%). It is therefore '
          'carried by other blink-related features (blink duration, closure fractions over 60 s windows) and by the frozen anchor. The '
          'siren is protected because it needs visible eye evidence, but the level-1 warning can stay on for up to a minute after a '
          'burst of rapid blinking. Expressing those features relative to the driver as well, and collecting real (not acted) '
          'drowsiness data, is the next step.',
          'سوگیری فراوانی پلک‌زدن. در دادهٔ آموزشی نمایشی پلک‌زدن مکرر بیشتر از رانندگان خواب‌آلود می‌آید؛ پس مدل‌ها وقتی فردی واقعی با '
          'چشم کاملاً باز زیاد پلک می‌زند ریسک را بالا می‌برند (جلسه‌های وب‌کم E1 و N7). دفترچه نرخ طبیعی پلک‌زدن را تفاوتی فردی می‌داند؛ '
          'پس آن را شخصی‌سازی کردیم (بخش ۲-۳): روی دادهٔ مرجع تطبیق ناایمن بهتر شد و AUROC و نرخ تشخیص اندکی بالا رفتند، اما در '
          'جلسه‌های وب‌کم این سوگیری تغییری نکرد (سهم سطح ۱ در N7 از ۴۴٪ به ۴۵٪). پس این سوگیری در ویژگی‌های دیگر مرتبط با پلک (مدت '
          'پلک‌زدن، سهم بسته بودن در پنجره‌های ۶۰ ثانیه‌ای) و در مدل لنگر منجمد است. آژیر محفوظ است چون به شواهد آشکار چشمی نیاز دارد، '
          'اما هشدار سطح ۱ ممکن است تا یک دقیقه پس از پلک‌زدن سریع روشن بماند. نسبی کردن این ویژگی‌ها نسبت به خود راننده و گردآوری '
          'دادهٔ خواب‌آلودگی واقعی (نه نمایشی) گام بعدی است.'),
        x(f'The new operating point trades recall for far fewer false alarms: on new drivers the level-1 recall is {f(r("adaptive","recall"))} '
          f'instead of 0.975, while the false-alarm rate falls from 0.636 to {f(r("adaptive","far"))} and macro-F1 rises from 0.632 to '
          f'{f(r("adaptive","macro_f1"))}. We chose it because a warning that is on most of the time for an alert driver is ignored in practice.',
          f'نقطهٔ کار جدید کمی از نرخ تشخیص را با کاهش زیاد هشدار کاذب معاوضه می‌کند: روی رانندگان جدید نرخ تشخیص سطح ۱ به جای 0.975 '
          f'برابر {f(r("adaptive","recall"))} است، در حالی که هشدار کاذب از 0.636 به {f(r("adaptive","far"))} کاهش و Macro-F1 از 0.632 به '
          f'{f(r("adaptive","macro_f1"))} افزایش می‌یابد. آن را برگزیدیم چون هشداری که برای رانندهٔ هوشیار بیشتر وقت‌ها روشن است، در عمل '
          'نادیده گرفته می‌شود.')])

    # ---------------------------------------------------------------- 7. webcam
    H(x('7. Real-world validation with a webcam', '۷. اعتبارسنجی در دنیای واقعی با وب‌کم'))
    Pp(x('The benchmark contains four acted drivers. To see how the system behaves on a real face, we ran it live in the browser '
         'prototype (Section 9) and recorded scripted test sessions while watching a driving video, as a driver watches the road: the '
         'per-frame EAR, the head pitch and the user\'s own label (alert / acting drowsy, toggled with a button); no images are '
         'stored. eval_webcam.py re-scores every recording exactly as the live server does and reports the share of alert time with '
         'a warning and the detection and delay of acted drowsy episodes. Each failure found this way was traced to its cause, '
         'fixed, and the fix was checked on all recordings and on the full benchmark before it was kept.',
         'دادهٔ مرجع چهار رانندهٔ نمایشی دارد. برای دیدن رفتار سامانه روی چهرهٔ واقعی، آن را به‌صورت زنده در نمونهٔ مرورگری (بخش ۹) '
         'اجرا کردیم و جلسه‌های آزمون برنامه‌ریزی‌شده را هنگام تماشای ویدئوی رانندگی (مانند نگاه راننده به جاده) ضبط کردیم: EAR هر '
         'فریم، زاویهٔ سر و برچسب خود کاربر (هوشیار / نمایش خواب‌آلودگی، با یک دکمه)؛ هیچ تصویری ذخیره نمی‌شود. eval_webcam.py هر '
         'ضبط را دقیقاً مانند سرور زنده دوباره امتیاز می‌دهد و سهم زمان هوشیاری همراه با هشدار و تشخیص و تأخیر دوره‌های خواب‌آلودگی '
         'نمایشی را گزارش می‌کند. علت هر شکستی که به این روش پیدا شد ردیابی و رفع شد، و هر اصلاح پیش از پذیرش روی همهٔ ضبط‌ها و روی '
         'کل ارزیابی دادهٔ مرجع بررسی شد.'))
    H(x('7.1 Test scenarios', '۷-۱ سناریوهای آزمون'), 2)
    TB([x('Code', 'کد'), x('Real-life situation', 'موقعیت واقعی'), x('Expected', 'رفتار مورد انتظار')], [
        ['N1', x('Normal attentive driving', 'رانندگی عادی و هوشیار'), x('No warnings', 'بدون هشدار')],
        ['N2', x('Mirror and blind-spot checks (head turns)', 'نگاه به آینه‌ها و نقطهٔ کور (چرخش سر)'), x('No warnings', 'بدون هشدار')],
        ['N4', x('Talking and laughing with a passenger; reading a phone', 'صحبت و خنده با سرنشین؛ خواندن از گوشی'), x('No drowsiness warning; LOOKING DOWN for the phone', 'بدون هشدار خواب‌آلودگی؛ «نگاه به پایین» برای گوشی')],
        ['N7', x('Rapid blinking (dry eyes), then eyelid flutter', 'پلک‌زدن سریع (خشکی چشم)، سپس لرزش پلک'), x('No warning while the eyes reopen fully', 'بدون هشدار تا وقتی چشم کامل باز می‌شود')],
        ['D1D2', x('Microsleeps (2–4 s) and heavy eyelids', 'ریزخواب (۲ تا ۴ ثانیه) و پلک سنگین'), x('Alarm within about 1.5–2 s / 5 s', 'آژیر در حدود ۱٫۵ تا ۲ ثانیه / ۵ ثانیه')],
        ['D4', x('Head nods: eyes close, then the head drops', 'چرت سر: چشم بسته می‌شود، سپس سر می‌افتد'), x('Drowsiness alarm, not LOOKING DOWN', 'آژیر خواب‌آلودگی، نه «نگاه به پایین»')],
        ['E1–E3', x('Early free sessions: alert use with two acted episodes; phone reading (E2 before head pitch was recorded)', 'جلسه‌های آزاد اولیه: استفادهٔ هوشیار با دو دورهٔ نمایشی؛ خواندن از گوشی (E2 پیش از ثبت زاویهٔ سر)'), '–'],
    ], x('Table 6. Webcam test scenarios (one user, laptop camera at eye level).', 'جدول ۶. سناریوهای آزمون وب‌کم (یک کاربر، دوربین لپ‌تاپ هم‌تراز چشم).'))
    H(x('7.2 What live testing found and changed', '۷-۲ آنچه آزمون زنده یافت و تغییر داد'), 2)
    BL([x('Deep normal blinks raised the siren. Webcam blinks close fully (EAR 0.10–0.15), unlike the shallow blinks in the dataset, so two '
          'or three normal blinks filled "10% of the last 3 s closed". The eye-evidence rule now counts only closures longer than a normal '
          'blink (≥ 0.4 s; at least 5% of the last 3 s).',
          'پلک‌زدن‌های عمیق و عادی آژیر می‌دادند. پلک‌زدن در وب‌کم کامل بسته می‌شود (EAR 0.10 تا 0.15)، برخلاف پلک‌های کم‌عمق داده، '
          'پس دو یا سه پلک عادی شرط «۱۰٪ از ۳ ثانیهٔ اخیر بسته» را پر می‌کرد. قاعدهٔ شواهد چشمی اکنون فقط بسته‌شدن‌های طولانی‌تر از '
          'پلک عادی (۰٫۴ ثانیه و بیشتر؛ دست‌کم ۵٪ از ۳ ثانیهٔ اخیر) را می‌شمارد.'),
        x('An alert face was warned about 95% of the time. The cause was the uncertain path: any frame whose conformal set held both classes '
          'became a warning at half the threshold, and an alert face sits at a risk of about 0.55–0.6. Uncertainty is now its own state '
          '("unsure, no warning"); it never suppresses a warning, and no longer creates one below the threshold.',
          'چهرهٔ هوشیار حدود ۹۵٪ زمان هشدار می‌گرفت. علت، مسیر نامطمئن بود: هر فریمی که مجموعهٔ همدیسش هر دو کلاس را داشت، از نیمهٔ '
          'آستانه هشدار می‌شد و ریسک چهرهٔ هوشیار حدود 0.55 تا 0.6 است. عدم قطعیت اکنون وضعیت جداگانه است («نامطمئن · بدون هشدار»)؛ '
          'هرگز هشداری را سرکوب نمی‌کند و دیگر زیر آستانه هشدار هم نمی‌سازد.'),
        x('The operating point was too low. Maximising macro-F1 on data that is 55% drowsy chose a threshold an alert webcam user sat above. '
          'It is now a false-alarm budget fitted on training drivers only (Section 2.5): threshold 0.55 → 0.63, hysteresis 0.1 → 0.05.',
          'نقطهٔ کار بیش از حد پایین بود. بیشینه کردن Macro-F1 روی داده‌ای که ۵۵٪ آن خواب‌آلود است آستانه‌ای انتخاب کرد که کاربر هوشیار '
          'وب‌کم بالای آن بود. اکنون بودجهٔ هشدار کاذب است که فقط روی رانندگان آموزشی برازش می‌شود (بخش ۲-۵): آستانه از 0.55 به 0.63 و '
          'پسماند از 0.1 به 0.05.'),
        x('Microsleeps were missed or late (none, 5.9 s, 7.4 s). Fully closed eyes read EAR 0.00–0.02, which the input check flags as '
          'invalid, and one-frame landmark jitter broke the closure count. Such frames now count as closed and up to 0.13 s of jitter does '
          'not break a closure; the server also answers each request with a fresh state (it used to score once per second, adding up to '
          '1.5 s). Siren after the eyes close: 1.7–2.1 s.',
          'ریزخواب‌ها از دست می‌رفتند یا دیر تشخیص داده می‌شدند (هیچ، ۵٫۹ و ۷٫۴ ثانیه). چشم کاملاً بسته EAR برابر 0.00 تا 0.02 دارد که '
          'بررسی ورودی آن را نامعتبر می‌داند و لرزش تک‌فریمی نقاط، شمارش بسته بودن را قطع می‌کرد. اکنون این فریم‌ها بسته شمرده می‌شوند و '
          'لرزش تا ۰٫۱۳ ثانیه بسته بودن را قطع نمی‌کند؛ سرور هم به هر درخواست با وضعیت تازه پاسخ می‌دهد (پیش‌تر هر ثانیه یک بار امتیاز '
          'می‌داد و تا ۱٫۵ ثانیه تأخیر می‌افزود). آژیر پس از بسته شدن چشم: ۱٫۷ تا ۲٫۱ ثانیه.'),
        x('After about two minutes the EAR-only driver-switch detector mistook narrowed eyes or looking down for a new driver and reset the '
          'profile. One live session is one person, so the switch detector is off inside a session; "reset session" is the driver change, '
          'as ignition and seat signals would be in a vehicle. It stays in the benchmark (D05).',
          'پس از حدود دو دقیقه، آشکارساز تعویض راننده که فقط بر EAR تکیه دارد چشم تنگ یا نگاه به پایین را رانندهٔ جدید پنداشت و پروفایل '
          'را بازنشانی کرد. هر جلسهٔ زنده یک نفر است؛ پس آشکارساز تعویض در جلسه خاموش است و «شروع دوباره» همان تعویض راننده است، چنان‌که '
          'در خودرو سیگنال استارت و صندلی چنین است. این آشکارساز در ارزیابی دادهٔ مرجع (D05) باقی است.'),
        x('Reading a phone produced drowsiness alarms (lowered lids look like half-closed eyes). This led to the head-pose gate (Section 7.3).',
          'خواندن از گوشی آژیر خواب‌آلودگی می‌داد (پلک پایین‌آمده شبیه چشم نیمه‌بسته است). این به دروازهٔ وضعیت سر انجامید (بخش ۷-۳).'),
        x('Natural blink rate (named in the booklet as an individual difference) is now learned per driver and the adaptive model sees '
          'blink rate only relative to it (Section 2.3). It improved the benchmark slightly but did not remove the blink-frequency bias '
          'seen live (Section 6).',
          'نرخ طبیعی پلک‌زدن (که دفترچه آن را تفاوتی فردی می‌داند) اکنون برای هر راننده آموخته می‌شود و مدل تطبیقی نرخ پلک‌زدن را فقط '
          'نسبت به آن می‌بیند (بخش ۲-۳). این تغییر دادهٔ مرجع را اندکی بهتر کرد ولی سوگیری فراوانی پلک‌زدن را که در آزمون زنده دیده شد '
          'حذف نکرد (بخش ۶).'),
        x('Earlier fixes from the same process: closed-eye level from blink bottoms (people who blink rarely), a sustained-narrowing alarm, '
          'and a siren eye-evidence level of 80% of the open level (relaxed gaze sits at 85–92%).',
          'اصلاح‌های پیشین از همین فرایند: سطح چشم بسته از کف پلک‌زدن‌ها (برای افراد کم‌پلک)، آژیر تنگ‌ماندن پایدار و سطح شواهد چشمی '
          'آژیر برابر ۸۰٪ سطح باز (نگاه آرام ۸۵ تا ۹۲٪ است).')])
    H(x('7.3 Head-pose quality gate (deployment extension)', '۷-۳ دروازهٔ کیفیت وضعیت سر (افزونهٔ استقرار)'), 2)
    Pp(x('EAR alone cannot separate looking down from closing the eyes, so the live system adds a quality gate on the eye signal. The '
         'browser computes the head pitch from the same face landmarks (forehead-to-chin line in 3D); the server learns the driver\'s '
         'neutral pitch (30th percentile of head-up frames, so camera placement does not matter). While the head is tilted down by more '
         'than 12°, the eye reading is not measurable: those frames are skipped, so the model\'s clock pauses and it sees the eyes before '
         'and after the glance, joined. After 2 s the system shows a separate LOOKING DOWN warning (eyes off the road): the gate never '
         'makes the system silent, it names the right hazard. A head drop that starts with the eyes already closed (below 45% of the '
         'open level) is a drowsy nod and is not gated; if the eyes open again while the head stays down, it is reclassified as looking '
         'down. Two earlier variants failed on real recordings and were replaced: marking the frames missing (the cleaning step held '
         'the already lowered lids) and filling them with the open level (a flat, blink-free minute in the feature windows raised the '
         'risk after the glance).',
         'EAR به‌تنهایی نمی‌تواند نگاه به پایین را از بستن چشم جدا کند؛ پس سامانهٔ زنده دروازهٔ کیفیتی روی سیگنال چشم می‌افزاید. مرورگر '
         'زاویهٔ عمودی سر را از همان نقاط چهره (خط پیشانی تا چانه در سه‌بعد) محاسبه می‌کند و سرور زاویهٔ عادی راننده را یاد می‌گیرد (صدک '
         '۳۰ فریم‌های سربالا، تا جای دوربین اهمیتی نداشته باشد). وقتی سر بیش از ۱۲ درجه به پایین خم شود، خوانش چشم غیرقابل اندازه‌گیری '
         'است: آن فریم‌ها کنار گذاشته می‌شوند، پس ساعت مدل متوقف می‌شود و چشم‌ها را پیش و پس از نگاه، پیوسته می‌بیند. پس از ۲ ثانیه '
         'هشدار جداگانهٔ «نگاه به پایین» (چشم از جاده برداشته شده) نشان داده می‌شود: این دروازه هرگز سامانه را ساکت نمی‌کند، بلکه خطر '
         'درست را نام می‌برد. افتادن سری که با چشم از پیش بسته (زیر ۴۵٪ سطح باز) آغاز شود چرت خواب‌آلودگی است و از دروازه عبور '
         'نمی‌کند؛ اگر چشم در حالی که سر پایین است دوباره باز شود، «نگاه به پایین» طبقه‌بندی می‌شود. دو نسخهٔ پیشین روی ضبط‌های واقعی '
         'شکست خوردند و جایگزین شدند: علامت‌گذاری فریم‌ها به‌عنوان گمشده (مرحلهٔ پاک‌سازی پلک پایین‌آمده را نگه می‌داشت) و پر کردن '
         'آن‌ها با سطح باز (یک دقیقهٔ صاف و بی‌پلک در پنجره‌های ویژگی، ریسک را پس از نگاه بالا می‌برد).'))
    Pp(x('Compliance with the booklet: the reference dataset has no head pose, so the benchmarked model and all 14 metrics stay EAR-only. '
         'The booklet forbids only the driver ID and the true label as run-time inputs, and does not forbid camera signals. Because it also '
         'says that an "uncertain" status must not be used to avoid detecting drowsiness, the gate reports its own warning instead of '
         'silencing the system, and keeps the nod case.',
         'سازگاری با دفترچه: دادهٔ مرجع وضعیت سر ندارد؛ پس مدل ارزیابی‌شده و هر ۱۴ شاخص فقط-EAR می‌مانند. دفترچه فقط شناسهٔ راننده و '
         'برچسب واقعی را به‌عنوان ورودی زمان بهره‌برداری ممنوع کرده و سیگنال‌های دوربین را منع نکرده است. چون دفترچه همچنین می‌گوید '
         'وضعیت «نامطمئن» نباید راه فرار از تشخیص خواب‌آلودگی باشد، این دروازه به جای ساکت کردن سامانه هشدار خودش را می‌دهد و حالت چرت '
         'را حفظ می‌کند.'))
    H(x('7.4 Results', '۷-۴ نتایج'), 2)
    if WC.exists():
        g_ = pd.read_csv(WC); g_ = g_[g_.adaptation == 'on'].reset_index(drop=True)
        n_ = pd.read_csv(WN) if WN.exists() else None
        b_ = pd.read_csv(WB) if WB.exists() else None
        code = lambda fn: fn.split('_')[0]
        order = sorted(g_.file, key=lambda fn: ({'N': 0, 'D': 1, 'E': 2}.get(fn[0], 3), fn))
        rows = []
        for fn in order:
            w = g_[g_.file == fn].iloc[0]
            b = b_[b_.file == fn].iloc[0] if b_ is not None and (b_.file == fn).any() else None
            ng = n_[(n_.file == fn) & (n_.adaptation == 'on')].iloc[0] if n_ is not None else None
            ep = '–' if pd.isna(w.L2_drowsy_detected) else x(f'all, {w.L2_median_delay_s:.1f} s', f'همه، {w.L2_median_delay_s:.1f} ثانیه')
            rows.append([code(fn), f'{w.minutes:.1f}',
                         '–' if b is None else f'{b.L1_time_share_alert:.0%} / {b.L2_time_share_alert:.0%}',
                         f'{w.L1_time_share_alert:.0%} / {w.L2_time_share_alert:.0%}',
                         (f'{ng.L1_time_share_alert:.0%} / {ng.L2_time_share_alert:.0%}' if ng is not None and w.looking_down_share > 0 else '–'),
                         ep, f'{w.looking_down_share:.0%}' if w.looking_down_share > 0 else '–'])
        TB([x('Session', 'جلسه'), x('Minutes', 'دقیقه'), x('Before fixes: L1 / L2', 'پیش از اصلاح: سطح ۱ / ۲'),
            x('Submitted: L1 / L2', 'سامانهٔ تحویلی: سطح ۱ / ۲'), x('Without head gate', 'بدون دروازهٔ سر'),
            x('Acted episodes (siren, median delay)', 'دوره‌های نمایشی (آژیر، تأخیر میانه)'), x('Looking down', 'نگاه به پایین')], rows,
           x('Table 7. Share of alert time with a level-1 warning (CHECK DRIVER) / level-2 alarm (siren), before the live-test fixes '
             'and for the submitted system. Delays are measured from the moment the user pressed "acting drowsy", which precedes the eye '
             'closure by up to about 1 s.',
             'جدول ۷. سهم زمان هوشیاری همراه با هشدار سطح ۱ («بررسی راننده») / آژیر سطح ۲، پیش از اصلاح‌های آزمون زنده و برای سامانهٔ '
             'تحویلی. تأخیرها از لحظهٔ زدن دکمهٔ «نمایش خواب‌آلودگی» اندازه‌گیری شده‌اند که تا حدود ۱ ثانیه پیش از بسته شدن چشم است.'))
        al = g_.alert_min.sum()
        l1 = (g_.L1_time_share_alert * g_.alert_min).sum() / al
        l2 = (g_.L2_time_share_alert * g_.alert_min).sum() / al
        bl1 = bl2 = None
        if b_ is not None:
            mm = b_.merge(g_[['file', 'alert_min']], on='file')
            bl1 = (mm.L1_time_share_alert * mm.alert_min).sum() / mm.alert_min.sum()
            bl2 = (mm.L2_time_share_alert * mm.alert_min).sum() / mm.alert_min.sum()
        Pp(x(f'Over {len(g_)} sessions ({g_.minutes.sum():.0f} minutes, {al:.0f} of them alert), every acted drowsy episode raised the '
             f'siren (microsleeps, heavy eyelids and nods). During alert time the level-1 warning was on {l1:.0%} of the time and the siren '
             f'{l2:.0%}' + (f', against {bl1:.0%} and {bl2:.0%} before the fixes' if bl1 is not None else '') + '. Normal driving, mirror '
             'checks, talking and laughing gave no siren at all. Remaining false warnings come from two places: the phone session '
             'recorded before head pitch was logged (E2), and the blink-rate bias described in Section 6 (N7: after 30 s of rapid '
             'blinking the level-1 warning stayed on for about 45 s while the 60 s windows still contained it; the siren in N7 came from '
             '15 s of eyelid flutter in which the eyes never reopened beyond 70%, which a camera cannot tell from fighting sleep). The '
             'sample is one user and about half an hour; we report it as evidence of behaviour, not as a validated rate.',
             f'در {len(g_)} جلسه ({g_.minutes.sum():.0f} دقیقه که {al:.0f} دقیقهٔ آن هوشیار بود)، هر دورهٔ خواب‌آلودگی نمایشی آژیر داد '
             f'(ریزخواب، پلک سنگین و چرت سر). در زمان هوشیاری، هشدار سطح ۱ در {l1:.0%} زمان و آژیر در {l2:.0%} زمان فعال بود'
             + (f'، در برابر {bl1:.0%} و {bl2:.0%} پیش از اصلاح‌ها' if bl1 is not None else '') + '. رانندگی عادی، نگاه به آینه‌ها، '
             'صحبت و خنده هیچ آژیری ندادند. هشدارهای کاذب باقی‌مانده از دو جا می‌آیند: جلسهٔ گوشی که پیش از ثبت زاویهٔ سر ضبط شد (E2) و '
             'سوگیری نرخ پلک‌زدن که در بخش ۶ آمده است (N7: پس از ۳۰ ثانیه پلک‌زدن سریع، هشدار سطح ۱ حدود ۴۵ ثانیه روشن ماند، چون '
             'پنجره‌های ۶۰ ثانیه‌ای هنوز آن را در بر داشتند؛ آژیر در N7 از ۱۵ ثانیه لرزش پلکی آمد که در آن چشم هرگز بیش از ۷۰٪ باز نشد و '
             'دوربین آن را از جنگیدن با خواب تشخیص نمی‌دهد). نمونه یک کاربر و حدود نیم ساعت است؛ آن را شاهدی از رفتار سامانه گزارش '
             'می‌کنیم، نه نرخی اعتبارسنجی‌شده.'))
    H(x('7.5 Evaluated but not adopted', '۷-۵ ارزیابی‌شده ولی پذیرفته‌نشده'), 2)
    Pp(x('Before these fixes we also evaluated a second model version (v2: recall-floor operating point, a causal 3-frame median on the '
         'EAR and "webcam-like" training copies). On new drivers it was slightly worse on the main metrics (AUROC 0.823 vs 0.840 for the system at that time) and on '
         'the first webcam sessions its effect was mixed, so it was not adopted; the decision-rule fixes above addressed the real-world '
         'false alarms directly. Retraining the models to remove the blink-rate bias is the next step (Section 6).',
         'پیش از این اصلاح‌ها نسخهٔ دومی از مدل را هم ارزیابی کردیم (v2: نقطهٔ کار با کف نرخ تشخیص، میانهٔ علّی سه‌فریمی روی EAR و '
         'نسخه‌های آموزشی «شبیه وب‌کم»). روی رانندگان جدید در شاخص‌های اصلی اندکی بدتر بود (AUROC 0.823 در برابر 0.840) و اثرش روی '
         'نخستین جلسه‌های وب‌کم دوپاره بود؛ پس پذیرفته نشد و اصلاح‌های قواعد تصمیم در بالا مستقیماً به هشدارهای کاذب دنیای واقعی '
         'پرداختند. بازآموزی مدل‌ها برای حذف سوگیری نرخ پلک‌زدن گام بعدی است (بخش ۶).'))

    # ---------------------------------------------------------------- 8. vehicle
    H(x('8. From prototype to vehicle', '۸. از نمونهٔ اولیه تا خودرو'))
    Pp(x('The web prototype and an in-vehicle driver monitoring system (DMS) share the algorithm but almost nothing else. We treat the '
         'prototype as a validated algorithm design, not a product. The table lists what changes on the way to a vehicle.',
         'نمونهٔ وب و سامانهٔ پایش رانندهٔ درون خودرو (DMS) در الگوریتم مشترک‌اند ولی تقریباً در هیچ چیز دیگر. نمونه را طراحی '
         'الگوریتمی اعتبارسنجی‌شده می‌دانیم، نه محصول. جدول نشان می‌دهد در مسیر رسیدن به خودرو چه چیزهایی تغییر می‌کند.'))
    TB([x('Aspect', 'جنبه'), x('This prototype', 'این نمونه'), x('In-vehicle DMS', 'DMS درون خودرو')], [
        [x('Sensor', 'حسگر'), x('Laptop RGB webcam; NTHU-DDD acted recordings', 'وب‌کم RGB لپ‌تاپ؛ ضبط‌های نمایشی NTHU-DDD'),
         x('Near-infrared camera (940 nm) with IR illumination: works at night and through sunglasses; fixed mounting (steering column / A-pillar)',
           'دوربین مادون قرمز نزدیک (۹۴۰ نانومتر) با نوردهی IR: در شب و با عینک آفتابی کار می‌کند؛ نصب ثابت (ستون فرمان / ستون A)')],
        [x('Eye measurement', 'اندازه‌گیری چشم'), x('MediaPipe face mesh in the browser, EAR from 6 points', 'MediaPipe در مرورگر، EAR از ۶ نقطه'),
         x('Embedded face/eye landmark network trained on IR in-cabin data; eyelid aperture plus gaze and head pose',
           'شبکهٔ نهفتهٔ نقاط چهره و چشم آموزش‌دیده روی دادهٔ IR داخل کابین؛ گشودگی پلک به‌علاوهٔ جهت نگاه و وضعیت سر')],
        [x('Compute', 'پردازش'), x('Python + LightGBM on a PC (about 0.13 s of CPU per 0.5 s update)', 'پایتون و LightGBM روی رایانه (حدود ۰٫۱۳ ثانیه CPU در هر به‌روزرسانی ۰٫۵ ثانیه‌ای)'),
         x('Automotive SoC or ECU: C/C++ port, quantised network; the boosted trees can be compiled to plain C (e.g. with treelite), well under the 33 ms frame budget',
           'SoC یا ECU خودرویی: انتقال به C/C++، شبکهٔ کوانتیزه؛ درخت‌های تقویت‌شده به C ساده کامپایل می‌شوند (مثلاً با treelite)، بسیار کمتر از بودجهٔ ۳۳ میلی‌ثانیه')],
        [x('Signals', 'سیگنال‌ها'), x('EAR only (plus head pitch as a live quality gate)', 'فقط EAR (به‌علاوهٔ زاویهٔ سر به‌عنوان دروازهٔ کیفیت زنده)'),
         x('Fused eyes, head pose, yawning, gaze-off-road, steering / lane data, time on task', 'ترکیب چشم، وضعیت سر، خمیازه، نگاه خارج از جاده، دادهٔ فرمان و خط، مدت رانندگی')],
        [x('Alerting', 'هشداردهی'), x('Frame-level two-level warning', 'هشدار دوسطحی در سطح فریم'),
         x('Event-level HMI policy: sustained evidence, refractory periods, escalation (visual, then audible, then haptic), Euro NCAP warning timing',
           'سیاست HMI در سطح رویداد: شواهد پایدار، دورهٔ مکث، تشدید (دیداری، سپس صوتی، سپس لرزشی)، زمان‌بندی هشدار Euro NCAP')],
        [x('Validation', 'اعتبارسنجی'), x('4 acted drivers, leave-one-driver-out; webcam sessions', '۴ رانندهٔ نمایشی، کنار گذاشتن هر راننده؛ جلسه‌های وب‌کم'),
         x('Hundreds of drivers, real sleep deprivation (KSS/PVT ground truth), day/night, glasses, ethnicities; false alarms per hour on naturalistic drives',
           'صدها راننده، کم‌خوابی واقعی (معیار KSS/PVT)، روز و شب، عینک، قومیت‌های مختلف؛ هشدار کاذب در هر ساعت رانندگی طبیعی')],
        [x('Safety and standards', 'ایمنی و استانداردها'), x('Research prototype', 'نمونهٔ پژوهشی'),
         x('ISO 26262 (functional safety), ISO 21448 SOTIF (performance limits), Euro NCAP DSM protocols, EU General Safety Regulation (DDAW/ADDW)',
           'ISO 26262 (ایمنی عملکردی)، ISO 21448 SOTIF (محدودیت‌های عملکرد)، پروتکل‌های DSM در Euro NCAP، مقررات عمومی ایمنی اتحادیهٔ اروپا (DDAW/ADDW)')],
        [x('Privacy', 'حریم خصوصی'), x('Only EAR and head-pitch numbers leave the browser', 'فقط اعداد EAR و زاویهٔ سر از مرورگر خارج می‌شوند'),
         x('All processing on-board; no images stored or transmitted', 'همهٔ پردازش درون خودرو؛ بدون ذخیره یا ارسال تصویر')],
    ], x('Table 7. Prototype versus in-vehicle deployment.', 'جدول ۷. نمونهٔ اولیه در برابر استقرار درون خودرو.'))
    Pp(x('What carries over unchanged is the part this challenge is about: label-free self-calibration to the individual driver, the '
         'guards that stop adaptation from learning drowsiness as normal (frozen models, rollback, profile bank), the uncertainty-aware '
         'two-level decision, and the leave-one-driver-out evaluation. In a vehicle, the driver-switch problem that EAR alone cannot '
         'solve becomes easy: ignition, door and seat events, or face re-identification, select the profile.',
         'آنچه بدون تغییر منتقل می‌شود همان بخشی است که این چالش دربارهٔ آن است: خودکالیبراسیون بدون برچسب برای هر راننده، محافظ‌هایی '
         'که مانع می‌شوند تطبیق خواب‌آلودگی را عادی بیاموزد (مدل‌های منجمد، بازگردانی، بانک پروفایل)، تصمیم دوسطحی آگاه از عدم '
         'قطعیت و ارزیابی با کنار گذاشتن هر راننده. در خودرو، مسئلهٔ تعویض راننده که EAR به‌تنهایی نمی‌تواند حل کند ساده می‌شود: '
         'رویدادهای استارت، در و صندلی، یا بازشناسی چهره، پروفایل را انتخاب می‌کنند.'))
    Pp(x('Recommended path: (1) collect IR in-cabin data with real drowsiness from many drivers, with the official NTHU-DDD and UTA-RLDD '
         'as public starting points; (2) replace the frame-level warning with an event-level policy tuned on false alarms per hour; '
         '(3) fuse head pose and yawning to cover the drowsy frames the eyes cannot see; (4) port to the target SoC and validate under '
         'ISO 26262 / SOTIF. The calibrator keeps a few kilobytes of state (a 300-bin histogram per profile) and is O(1) per frame, so '
         'it is not a deployment bottleneck.',
         'مسیر پیشنهادی: (۱) گردآوری دادهٔ IR داخل کابین با خواب‌آلودگی واقعی از رانندگان بسیار، با NTHU-DDD رسمی و UTA-RLDD به‌عنوان '
         'نقطهٔ شروع عمومی؛ (۲) جایگزینی هشدار سطح فریم با سیاست سطح رویداد که بر اساس هشدار کاذب در ساعت تنظیم شود؛ (۳) ترکیب وضعیت '
         'سر و خمیازه برای پوشش فریم‌های خواب‌آلودی که چشم نمی‌بیند؛ (۴) انتقال به SoC هدف و اعتبارسنجی طبق ISO 26262 و SOTIF. '
         'کالیبراتور چند کیلوبایت وضعیت (هیستوگرام ۳۰۰ خانه‌ای برای هر پروفایل) نگه می‌دارد و برای هر فریم O(1) است؛ پس گلوگاه '
         'استقرار نیست.'))

    # ---------------------------------------------------------------- 9. reproducibility
    H(x('9. Reproducibility and prototype', '۹. تکرارپذیری و نمونهٔ اولیه'))
    Pp(x('Run in order: selftest.py, run_eval.py --k 3 --pair-k 3, train.py --k 3, make_demo.py --results results/full, '
         'report/figures.py results/full, report/build_report.py results/full, docs/build_docs.py; eval_webcam.py data/webcam/*.csv '
         'for the webcam sessions. All seeds are fixed. Everything runs on a CPU with numpy, pandas, scikit-learn and LightGBM (plus '
         'plotly, matplotlib and python-docx for the demo and documents; pinned in requirements.txt and requirements-dev.txt).',
         'به ترتیب اجرا کنید: selftest.py، run_eval.py --k 3 --pair-k 3، train.py --k 3، make_demo.py --results results/full، '
         'report/figures.py results/full، report/build_report.py results/full، docs/build_docs.py؛ و eval_webcam.py data/webcam/*.csv '
         'برای جلسه‌های وب‌کم. همهٔ بذرهای تصادفی ثابت‌اند. همه چیز روی CPU با numpy، pandas، scikit-learn و LightGBM اجرا می‌شود '
         '(به‌علاوهٔ plotly، matplotlib و python-docx برای دمو و اسناد؛ نسخه‌ها در requirements.txt و requirements-dev.txt ثابت شده‌اند).'))
    Pp(x('The prototype is a small web app (python3 app_server.py, or the provided Dockerfile) with three pages: an overview with the '
         'key results, a dataset replay of held-out drivers (eyes drawn from the EAR, the two warning levels, the learned baseline and '
         'adaptation events) and a live webcam test. In the live test, face landmarks run in the browser and only EAR and head-pitch '
         'numbers reach the server, which runs the system incrementally (about 0.13 s of CPU per 0.5 s update, identical results to '
         'the offline pipeline) and shows what it has learned about the user\'s eyes, with and without adaptation. All libraries and '
         'the face model are bundled, so it runs without internet. The interface is bilingual (Persian, the default, and English), '
         'works on phones, and is deployed at https://drowsiness.mahdidev.ir.',
         'نمونهٔ اولیه یک برنامهٔ وب کوچک است (python3 app_server.py یا Dockerfile همراه) با سه صفحه: نمای کلی با نتایج اصلی، بازپخش '
         'دادهٔ رانندگان کنارگذاشته (چشم‌های رسم‌شده از EAR، دو سطح هشدار، سطح پایهٔ آموخته‌شده و رویدادهای تطبیق) و آزمون زندهٔ '
         'وب‌کم. در آزمون زنده نقاط چهره در مرورگر محاسبه می‌شوند و فقط اعداد EAR و زاویهٔ سر به سرور می‌رسند که سامانه را به‌صورت '
         'افزایشی اجرا می‌کند (حدود ۰٫۱۳ ثانیه CPU در هر به‌روزرسانی ۰٫۵ ثانیه‌ای، با نتایج یکسان با خط لولهٔ آفلاین) و نشان می‌دهد '
         'دربارهٔ چشم‌های کاربر چه آموخته است، با و بدون تطبیق. همهٔ کتابخانه‌ها و مدل چهره همراه برنامه‌اند و بدون اینترنت اجرا '
         'می‌شود. رابط کاربری دوزبانه است (پیش‌فرض فارسی، و انگلیسی)، روی تلفن همراه کار می‌کند و در https://drowsiness.mahdidev.ir '
         'مستقر است.'))
    IMG(FIG / 'app_replay.png', 13, x('Figure 7. Dataset replay of a driver the system never saw in training, at a drowsiness alarm: eyes drawn from the '
                                      'recorded EAR, probability, uncertainty, adaptive parameters, adaptation status and warning history (booklet part F).',
                                      'شکل ۷. بازپخش داده‌های رانندهٔ ناآشنا در لحظهٔ هشدار خواب‌آلودگی: چشم‌های رسم‌شده از EAR ثبت‌شده، احتمال، عدم قطعیت، '
                                      'پارامترهای تطبیقی، وضعیت تطبیق و تاریخچهٔ هشدار (بند «و» دفترچه).'))
    IMG(FIG / 'app_live.png', 17, x('Figure 8. Live webcam test (team member, laptop camera). Left: alert, while the system is still learning the user\'s eyes '
                                    '(learning bar), state OK. Right: eyes closed with the head dropping, a microsleep: DROWSINESS ALARM. Only eye measurements '
                                    'leave the browser.',
                                    'شکل ۸. آزمون زندهٔ وب‌کم (یکی از اعضای تیم، دوربین لپ‌تاپ). چپ: هوشیار، در حالی که سامانه هنوز چشم‌های کاربر را یاد '
                                    'می‌گیرد (نوار یادگیری)، وضعیت «عادی». راست: بسته شدن چشم و افتادن سر، یک ریزخواب: «هشدار خواب‌آلودگی». فقط اندازه‌گیری چشم '
                                    'از مرورگر خارج می‌شود.'))

    # ---------------------------------------------------------------- 10. compliance
    H(x('10. Compliance with the booklet', '۱۰. انطباق با دفترچه'))
    Pp(x('Every requirement, rule, output and metric of challenge DMS-01 and where this report and the code address it.',
         'هر الزام، قاعده، خروجی و شاخص چالش DMS-01 و جایی که این گزارش و کد به آن پرداخته‌اند.'))
    TB([x('Booklet item', 'مورد دفترچه'), x('How it is addressed', 'نحوهٔ پاسخ'), x('Where', 'محل')], [
        [x('Problem: fixed, shared thresholds fail because of eye size, face shape, natural blink rate and eyelid-closure pattern',
           'مسئله: آستانه‌های ثابت و یکسان به‌خاطر اندازهٔ چشم، فرم چهره، نرخ طبیعی پلک‌زدن و الگوی بسته شدن پلک شکست می‌خورند'),
         x('Per-driver open level, closed level (blink bottoms) and natural blink rate, all learned without labels; features relative to them',
           'سطح باز، سطح بسته (کف پلک‌زدن) و نرخ طبیعی پلک‌زدن هر راننده، همه بدون برچسب آموخته می‌شوند؛ ویژگی‌ها نسبت به آن‌ها'), '2.3, 7.2'],
        [x('Learn online without prior knowledge of the driver or manual calibration', 'یادگیری برخط بدون شناخت قبلی راننده و بدون کالیبراسیون دستی'),
         x('Session self-calibration from the first frame; no set-up step', 'خودکالیبراسیون جلسه از نخستین فریم؛ بدون مرحلهٔ تنظیم'), '2.3'],
        [x('Adaptation must not reduce detection of dangerous states', 'تطبیق نباید توان تشخیص وضعیت خطرناک را کاهش دهد'),
         x('Frozen models, static safety floor, rollback; unsafe-adaptation measurement', 'مدل‌های منجمد، کف ایمنی ثابت، بازگردانی؛ سنجش تطبیق ناایمن'), '2.4, 5.3'],
        [x('A) Temporal features of eye behaviour', 'الف) ویژگی‌های زمانی رفتار چشم'), x('Causal multi-scale EAR, blink and closure features', 'ویژگی‌های علّی چندمقیاسی EAR، پلک‌زدن و بسته‌شدن'), '2.2'],
        [x('B) Initial model for unseen drivers, used as the reference', 'ب) مدل اولیه برای رانندگان ناآشنا به‌عنوان مرجع'),
         x('Static anchor model; every result is compared with it', 'مدل لنگر ثابت؛ همهٔ نتایج با آن مقایسه می‌شوند'), '2, 5.1, 5.2'],
        [x('C) Self-calibration: no alert-start assumption; drowsy start, eye size, incomplete/invalid data, gradual change',
           'پ) خودکالیبراسیون: بدون فرض شروع هوشیار؛ شروع خواب‌آلود، اندازهٔ چشم، دادهٔ ناقص و نامعتبر، تغییر تدریجی'),
         x('Whole-history quantiles; scenarios D02, D03 (eye size, drift), D08', 'چندک‌های کل تاریخچه؛ سناریوهای D02، D03 (اندازهٔ چشم، رانش)، D08'), '2.3, 5.2'],
        [x('D) Continual learning without labels: what to learn, when to limit or stop', 'ت) یادگیری مستمر بدون برچسب: چه چیزی آموخته شود، کی محدود یا متوقف شود'),
         x('Adaptation status ACTIVE / LIMITED / FROZEN / RESET / OFF; learning only from valid, good-quality frames', 'وضعیت تطبیق فعال / محدود / متوقف / بازنشانی / خاموش؛ یادگیری فقط از فریم‌های معتبر و باکیفیت'), '2.4, 10.1'],
        [x('D) Learning new drivers; distribution shift', 'ت) یادگیری رانندگان جدید؛ تغییر توزیع'), x('D01; driver-switch soft reset and profile bank; D05', 'D01؛ بازنشانی نرم و بانک پروفایل؛ D05'), '2.4, 5.4'],
        [x('D) Concept drift', 'ت) رانش مفهوم'), x('Handled by design: the feature-to-state mapping is frozen and guarded (Section 10.1)', 'با طراحی: نگاشت ویژگی به وضعیت منجمد و محافظت‌شده است (بخش ۱۰-۱)'), '10.1'],
        [x('D) Do not learn dangerous behaviour as normal', 'ت) رفتار خطرناک را عادی نیاموزد'), x('Slow whole-history estimates, rollback; D04 unsafe adaptation', 'برآوردهای کند کل تاریخچه، بازگردانی؛ تطبیق ناایمن D04'), '2.3, 2.4, 5.3'],
        [x('D) Catastrophic forgetting', 'ت) فراموشی فاجعه‌بار'), x('Profile bank restores a returning driver; D06 forgetting measure', 'بانک پروفایل رانندهٔ بازگشته را بازیابی می‌کند؛ معیار فراموشی D06'), '2.4, 5.4'],
        [x('D) Updates under uncertainty; rollback after unsuitable adaptation', 'ت) به‌روزرسانی در عدم قطعیت؛ بازگشت پس از تطبیق نامناسب'),
         x('Quality-gated learning, freeze after rollback (Section 10.1); rollback to snapshots', 'یادگیری مشروط به کیفیت، توقف پس از بازگردانی (بخش ۱۰-۱)؛ بازگردانی به نسخه‌های قبلی'), '2.4, 10.1'],
        [x('E) State confidence; declare uncertain; never use it to dodge detection', 'ث) اعلام اطمینان؛ اعلام نامطمئن؛ نه برای فرار از تشخیص'),
         x('Uncertainty output and UNCERTAIN state; never suppresses a warning (0 suppressed frames; selftest)', 'خروجی عدم قطعیت و وضعیت نامطمئن؛ هرگز هشدار را سرکوب نمی‌کند (۰ فریم سرکوب‌شده؛ selftest)'), '2.5, 5.3'],
        [x('F) Prototype: replay with EAR, probability, state, uncertainty, adaptive parameters, learning status, warning history',
           'ج) نمونهٔ اولیه: بازپخش با EAR، احتمال، وضعیت، عدم قطعیت، پارامترهای تطبیقی، وضعیت یادگیری، تاریخچهٔ هشدار'),
         x('Dataset replay page shows all seven; plus a live webcam page', 'صفحهٔ بازپخش هر هفت مورد را نشان می‌دهد؛ به‌علاوهٔ صفحهٔ زندهٔ وب‌کم'), '9'],
        [x('Outputs: probability, uncertainty, adaptation status, warning status, calibration parameters', 'خروجی‌ها: احتمال، عدم قطعیت، وضعیت تطبیق، وضعیت هشدار، پارامترهای کالیبراسیون'),
         x('All five per frame', 'هر پنج مورد برای هر فریم'), '2.5'],
        [x('Test scenarios D01–D12', 'سناریوهای آزمون D01 تا D12'), x('All twelve, from held-out drivers only', 'هر دوازده، فقط از رانندگان کنارگذاشته'), '4, 5'],
        [x('Rule 1: use the reference dataset', 'قاعدهٔ ۱: استفاده از دادهٔ مرجع'), x('All training and benchmark results use it only', 'همهٔ آموزش و نتایج ارزیابی فقط از آن است'), '1'],
        [x('Rule 2: a fixed EAR threshold alone is not acceptable', 'قاعدهٔ ۲: آستانهٔ ثابت EAR به‌تنهایی پذیرفته نیست'), x('Learned models with self-calibration; fixed threshold only as a baseline', 'مدل‌های آموخته با خودکالیبراسیون؛ آستانهٔ ثابت فقط به‌عنوان مبنا'), '2, 5.1'],
        [x('Rule 3: no manual calibration per driver', 'قاعدهٔ ۳: بدون کالیبراسیون دستی'), x('None', 'هیچ'), '2.3'],
        [x('Rule 4: no test labels in online adaptation', 'قاعدهٔ ۴: بدون برچسب آزمون در تطبیق برخط'), x('Labels never reach the calibrator or the models at run time (selftest)', 'برچسب هرگز در زمان اجرا به کالیبراتور یا مدل نمی‌رسد (selftest)'), '1, 2'],
        [x('Rule 5: preprocessing and normalisation from training data or allowed past observations', 'قاعدهٔ ۵: پیش‌پردازش و نرمال‌سازی از دادهٔ آموزشی یا مشاهدات مجاز گذشته'),
         x('All fitted on training drivers (inner out-of-fold) or the driver\'s own past frames; one disclosure (Section 10.3)', 'همه روی رانندگان آموزشی (خارج از فولد درونی) یا فریم‌های گذشتهٔ خود راننده برازش می‌شوند؛ یک افشا (بخش ۱۰-۳)'), '2, 10.3'],
        [x('Rule 6: fewer false alarms must not unduly increase missed dangerous states', 'قاعدهٔ ۶: کاهش هشدار کاذب نباید عدم تشخیص را به‌طور نامطلوب افزایش دهد'),
         x('Argued with numbers in Section 10.2', 'با اعداد در بخش ۱۰-۲ استدلال شده است'), '10.2'],
        [x('Rule 7: compare the adaptive model with a static, non-adaptive one', 'قاعدهٔ ۷: مقایسهٔ مدل تطبیقی با مدل ثابت غیرتطبیقی'), x('Static anchor and adaptation-off (D11) in every table', 'لنگر ثابت و تطبیق خاموش (D11) در همهٔ جدول‌ها'), '5'],
        [x('14 evaluation metrics (four main)', '۱۴ شاخص ارزیابی (چهار شاخص اصلی)'), x('All reported', 'همه گزارش شده‌اند'), '5.0'],
        [x('Deliverables: report (Word and PDF); Python source with online learning, evaluation and prototype', 'تحویلی‌ها: گزارش (Word و PDF)؛ کد پایتون با یادگیری برخط، ارزیابی و نمونهٔ اولیه'),
         x('This report in English and Persian; repository with README and run order', 'این گزارش به انگلیسی و فارسی؛ مخزن با README و ترتیب اجرا'), '9'],
        [x('Solvable on a PC without a camera', 'قابل انجام روی رایانهٔ شخصی بدون دوربین'), x('Yes; CPU only. The webcam test is an optional extra', 'بله؛ فقط CPU. آزمون وب‌کم افزونهٔ اختیاری است'), '5.5, 9'],
    ], x('Table 8. Booklet requirements and where they are addressed.', 'جدول ۸. الزامات دفترچه و محل پاسخ به آن‌ها.'))
    H(x('10.1 Concept drift and learning under uncertainty', '۱۰-۱ رانش مفهوم و یادگیری در عدم قطعیت'), 2)
    Pp(x('Concept drift, a change in how the features relate to the driver\'s state, cannot be learned safely without labels: any '
         'label-free update of that mapping is exactly the mechanism that could learn drowsiness as normal. We therefore keep the '
         'mapping fixed (frozen models trained on labelled drivers) and adapt only the inputs to the individual driver (open and closed '
         'levels, natural blink rate). A drift that does slip through shows up as disagreement with the frozen static model, which '
         'triggers a rollback, and the static safety floor keeps raising alarms in the meantime. Updates under uncertainty: the '
         'calibrator learns only from valid frames whose quality score is at least 0.8 (status ACTIVE); otherwise it holds its '
         'estimates (LIMITED); after a rollback it is FROZEN for 60 s; and in the live system frames with the head tilted down are '
         'never learned. Gating learning on the anchor model\'s confidence was tried and rejected (Section 3), because that model is '
         'itself fooled by atypical eyes.',
         'رانش مفهوم، یعنی تغییر رابطهٔ ویژگی‌ها با وضعیت راننده، بدون برچسب به‌طور ایمن آموختنی نیست: هر به‌روزرسانی بدون برچسب این '
         'نگاشت دقیقاً همان سازوکاری است که می‌تواند خواب‌آلودگی را عادی بیاموزد. بنابراین نگاشت را ثابت نگه می‌داریم (مدل‌های منجمد '
         'آموزش‌دیده روی رانندگان برچسب‌دار) و فقط ورودی‌ها را با هر راننده تطبیق می‌دهیم (سطح باز و بسته، نرخ طبیعی پلک‌زدن). رانشی '
         'که از این سد بگذرد به‌صورت ناهمخوانی با مدل ثابت منجمد دیده می‌شود که بازگردانی را آغاز می‌کند و در این میان کف ایمنی ثابت '
         'همچنان آژیر می‌دهد. به‌روزرسانی در عدم قطعیت: کالیبراتور فقط از فریم‌های معتبری می‌آموزد که امتیاز کیفیتشان دست‌کم 0.8 باشد '
         '(وضعیت فعال)؛ در غیر این صورت برآوردهایش را نگه می‌دارد (محدود)؛ پس از بازگردانی ۶۰ ثانیه متوقف است؛ و در سامانهٔ زنده '
         'فریم‌های با سر خم‌شده به پایین هرگز آموخته نمی‌شوند. مشروط کردن یادگیری به اطمینان مدل لنگر آزموده و کنار گذاشته شد (بخش ۳)، '
         'چون همان مدل با چشم‌های غیرمعمول فریب می‌خورد.'))
    H(x('10.2 Rule 6: fewer false alarms without undue misses', '۱۰-۲ قاعدهٔ ۶: هشدار کاذب کمتر بدون افزایش نامطلوب عدم تشخیص'), 2)
    Pp(x(f'Moving the operating point after the live tests changed the level-1 results on new drivers from recall 0.975 / false-alarm '
         f'rate 0.636 to recall {f(r("adaptive","recall"))} / false-alarm rate {f(r("adaptive","far"))}: the miss rate rose from 0.025 to '
         f'{f(1 - r("adaptive","recall"))} while false alarms fell by about {0.636 - r("adaptive","far"):.2f}, and macro-F1 rose from 0.632 to '
         f'{f(r("adaptive","macro_f1"))}. We consider this not undue for three reasons. First, the old recall was obtained by warning on two '
         'thirds of all alert frames, a warning drivers learn to ignore. Second, the safety paths that do not depend on the threshold '
         '(microsleep, sustained narrowing, static safety floor) are unchanged, and the level-2 alarm recall moved only from 0.258 to '
         f'{f(r("adaptive","alarm_recall"))} while its precision rose. Third, in the live tests every acted microsleep, heavy-eyelid '
         'episode and nod was still detected (Section 7.4).',
         f'جابه‌جایی نقطهٔ کار پس از آزمون‌های زنده، نتایج سطح ۱ روی رانندگان جدید را از نرخ تشخیص 0.975 / هشدار کاذب 0.636 به نرخ تشخیص '
         f'{f(r("adaptive","recall"))} / هشدار کاذب {f(r("adaptive","far"))} رساند: نرخ عدم تشخیص از 0.025 به {f(1 - r("adaptive","recall"))} '
         f'رسید در حالی که هشدار کاذب حدود {0.636 - r("adaptive","far"):.2f} کاهش یافت و Macro-F1 از 0.632 به {f(r("adaptive","macro_f1"))} '
         'رسید. این افزایش را به سه دلیل نامطلوب نمی‌دانیم. نخست، نرخ تشخیص پیشین با هشدار دادن روی دوسوم همهٔ فریم‌های هوشیار به دست '
         'می‌آمد، هشداری که راننده نادیده گرفتن آن را یاد می‌گیرد. دوم، مسیرهای ایمنی‌ای که به آستانه وابسته نیستند (ریزخواب، '
         'تنگ‌ماندن پایدار، کف ایمنی ثابت) تغییری نکرده‌اند و نرخ تشخیص آژیر سطح ۲ فقط از 0.258 به '
         f'{f(r("adaptive","alarm_recall"))} رسید در حالی که دقت آن بالا رفت. سوم، در آزمون‌های زنده هر ریزخواب، پلک سنگین و چرت سر '
         'نمایشی همچنان تشخیص داده شد (بخش ۷-۴).'))
    H(x('10.3 Rule 5: a disclosure about the operating point', '۱۰-۳ قاعدهٔ ۵: افشایی دربارهٔ نقطهٔ کار'), 2)
    Pp(x('The threshold itself is fitted on the training drivers only (out-of-fold), inside every evaluation fold. The size of the '
         'false-alarm budget (30%) is a design choice we made during the live tests; at that time we had also looked at how the '
         'held-out results change with the threshold. The value is therefore not entirely free of test-set influence. We kept a round '
         'budget rather than the value that would be best on the held-out drivers, and report the earlier operating point alongside '
         'it (Sections 6, 10.2) so the effect can be judged.',
         'خود آستانه فقط روی رانندگان آموزشی (خارج از فولد) و درون هر فولد ارزیابی برازش می‌شود. اندازهٔ بودجهٔ هشدار کاذب (۳۰٪) '
         'انتخابی طراحی است که در جریان آزمون‌های زنده کردیم؛ در آن زمان تغییر نتایج رانندگان کنارگذاشته با آستانه را هم دیده بودیم. '
         'بنابراین این مقدار کاملاً از اثر دادهٔ آزمون آزاد نیست. به جای مقداری که روی رانندگان کنارگذاشته بهترین می‌بود، بودجه‌ای '
         'گرد نگه داشتیم و نقطهٔ کار پیشین را در کنار آن گزارش می‌کنیم (بخش‌های ۶ و ۱۰-۲) تا اثر آن قابل داوری باشد.'))

    H(x('References', 'منابع'))
    BL(['[1] Ajayi et al., "A Subject-Independent Temporal Framework for Behavioural Eye-Based Driver Drowsiness Detection", Sensors 26(19):6193, 2026.',
        '[2] Soukupová & Čech, "Real-Time Eye Blink Detection using Facial Landmarks", CVWW 2016.',
        '[3] Weng et al., "Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network", ACCV Workshops 2016 (NTHU-DDD).',
        '[4] Press et al., "RDumb: A simple approach that questions our progress in continual test-time adaptation", NeurIPS 2023.',
        '[5] Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021.',
        '[6] Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS 2017.'])
    return d


if __name__ == '__main__':
    build('en').build(HERE / 'DMS01_technical_report')
    build('fa').build(HERE / 'DMS01_technical_report_fa')
