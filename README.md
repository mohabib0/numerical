# CSC4104 — نظام مراقبة ذكي لقدرة سيرفر

## التشغيل
    pip install -r requirements.txt
    python main.py      # ينتج data.csv والرسوم في figures/ ويطبع النتائج
    python -m pytest -q # 30 اختبارًا

## مصدر البيانات
بيانات **مولّدة (محاكاة)** بالسكربت `generate_data.py` (seed = 4104) بتاريخ 2026-12-26.
P(t) = 220 - 100·exp(-0.06 t) وات، t = 0..48 دقيقة، خطوة 1 دقيقة، ضوضاء منتظمة ±2%.
تعديلات متعمدة: القيمة عند t=30 محذوفة، وقراءة t=15 مضروبة في 1.12.
`data_raw.csv` النسخة الأصلية، و `data.csv` بعد التنظيف.

## الملفات
common (H) · a_data (A) · b_interp (B) · c_fit (C) · d_roots (D) · e_diff (E) · f_integrate (F) · g_ode (G) · main (H)

## المكتبات
numpy و matplotlib و pytest. لا نستخدم scipy.

## الإفصاح عن الذكاء الاصطناعي
استُخدم Claude (Anthropic) في كتابة مسودة الكود والاختبارات والتقرير. كل عضو مسؤول عن مراجعة جزئه وشرحه.
