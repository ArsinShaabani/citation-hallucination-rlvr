# کاهش توهم ارجاع در مدل‌های زبانی بزرگ با یادگیری تقویتی (RLVR / GRPO)

این پروژه پیاده‌سازی کامل و توسعه‌یافته مقاله زیر است:
> **Reducing Citation Hallucinations in Large Language Models** — Rushank Goyal (Department of Computer Science, Stanford University)

علاوه بر بازتولید دقیق روش مقاله اصلی (**Existence-Only GRPO**)، نوآوری پژوهشی زیر برای تألیف **مقاله علمی تشویقی (+۲ نمره)** در کد پیاده‌سازی شده است:
> **Relevance-Aware RLVR:** ترکیب اعتبارسنجی قطعی وجود منبع (CrossRef + OpenAlex) با امتیازدهی **ارتباط معنایی** بین پرسش/جمله ادعا و عنوان/چکیده واقعی مقاله بازیابی‌شده، به‌منظور رفع ضعف اصلی مقاله در بخش‌های ۴.۶ و ۶ (جلوگیری از انحراف مدل به سمت مقالات مشهور اما نامرتبط).

---

## فرمول‌بندی ریاضی تابع پاداش

در مقاله اصلی (معادله ۱)، تابع پاداش فقط وجود منبع را بررسی می‌کند:
$$R_{\text{exist}} = \frac{N_{\text{valid}} - 2 N_{\text{invalid}}}{N} - 0.1 \frac{k}{|S|}, \qquad R = -1 \;\text{اگر}\; N = 0$$

در روش پیشنهادی ما (**Relevance-Aware RLVR**)، برای هر ارجاع معتبر $i \in V_{\text{valid}}$، امتیاز ارتباط معنایی کالیبره‌شده $\text{rel}_i \in [0, 1]$ محاسبه شده و تابع پاداش تعمیم‌یافته زیر تعریف می‌شود:
$$R_{\text{rel}} = \frac{\sum_{i \in V_{\text{valid}}} \big((1 - \lambda) + \lambda \cdot \text{rel}_i\big) - 2 N_{\text{invalid}}}{N} - 0.1 \frac{k}{|S|}$$

- با $\lambda = 0$ دقیقاً به معادله (۱) مقاله اصلی می‌رسیم (ایده‌آل برای مطالعه حذفی / Ablation).
- بازه پاداش همچنان دقیقاً $[-2.1, +1.0]$ باقی می‌ماند (واریانس گرادیان پایین و پایدار).
- ارجاع جعلی همچنان جریمه $-2$ می‌گیرد؛ بنابراین مدل هرگز توهم‌زنی را به ارجاع واقعی ترجیح نمی‌دهد.
- ارجاع واقعی اما **نامرتبط** ($\text{rel}_i \approx 0$) به‌جای $+1$ تنها $(1 - \lambda)$ دریافت می‌کند و جلوی انحراف به مقالات مشهور نامرتبط گرفته می‌شود.

---

## ساختار پروژه

```text
citation-hallucination-rlvr/
├── configs/
│   └── presets.yaml               # تنظیمات آماده برای Colab T4 / Pro L4 / A100
├── src/
│   ├── parser.py                  # پارسر دوگذره لیست مراجع + نشانگرهای درون‌متنی [1], [1-3]
│   ├── verifier.py                # اعتبارسنج قطعی CrossRef + OpenAlex با مسیر سریع DOI و Cache
│   ├── relevance.py               # امتیازدهنده ارتباط معنایی (نوآوری: Embedding + Lexical fallback)
│   ├── reward.py                  # موتور تابع پاداش (حالت Existence و Relevance) + رابط TRL GRPO
│   ├── data.py                    # بارگذار و فیلتر COVID-QA (آموزش) و MedAESQA (ارزیابی)
│   ├── train_grpo.py              # اسکریپت آموزش GRPO + (Q)LoRA با پشتیبانی از cont750
│   ├── evaluate.py                # اسکریپت ارزیابی روی MedAESQA (40 سؤال × 4 خروجی = 160)
│   ├── audit.py                   # ممیزی ۶بخشی ضد Reward Hacking + تحلیل رفتاری و آزمون z
│   └── visualize.py               # تولید ۵ نمودار ۳۰۰ DPI استاندارد برای گزارش و مقاله
├── notebooks/
│   ├── 01_Verifier_and_Baseline_Eval.ipynb
│   ├── 02_GRPO_Training_Existence_vs_Relevance.ipynb
│   └── 03_Audit_Analysis_and_Plots.ipynb
├── tests/
│   └── test_pipeline.py           # مجموعه تست‌های واحد pytest
├── requirements.txt
└── README.md
```

---

## راهنمای سریع اجرا روی Google Colab یا Kaggle

1. در Google Colab می‌توانید پروژه را مستقیم از گیت‌هاب کلون کنید (یا داخل Google Drive در مسیر `MyDrive/citation-hallucination-rlvr` قرار دهید):
   ```bash
   !git clone https://github.com/ArsinShaabani/citation-hallucination-rlvr.git
   ```
2. نوت‌بوک‌های پوشه `notebooks/` را به ترتیب اجرا کنید:
   - **`01_Verifier_and_Baseline_Eval.ipynb`**: نصب کتابخانه‌ها، اجرای تست‌های `pytest`، دمو زنده تفاوت Existence و Relevance روی مثال CBD و ارزیابی مدل پایه.
   - **`02_GRPO_Training_Existence_vs_Relevance.ipynb`**: اجرای آموزش GRPO برای هر دو روش (مقاله اصلی و نوآوری ما) با ذخیره خودکار روی Google Drive و ارزیابی چک‌پوینت‌ها روی `MedAESQA`.
   - **`03_Audit_Analysis_and_Plots.ipynb`**: تولید خودکار جدول‌های مقایسه (`CSV`)، ممیزی ۶بخشی، آزمون‌های آماری و نمودارهای ۳۰۰ DPI در پوشه `outputs/figures/`.

### انتخاب Preset مناسب GPU شما (`configs/presets.yaml`)
| محیط اجرا | GPU | نام Preset | مدل پیشنهادی |
| :--- | :--- | :--- | :--- |
| Google Colab رایگان / Kaggle | T4 / P100 (16GB) | `colab_t4_fast` | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit QLoRA) |
| Google Colab Pro | L4 (24GB) | `colab_l4_3b` | `meta-llama/Llama-3.2-3B-Instruct` (4-bit QLoRA) |
| Colab Pro+ / Cloud | A100 (40–80GB) | `a100_8b_paper` | `meta-llama/Llama-3.1-8B-Instruct` (bf16 LoRA) |
