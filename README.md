# کاهش توهم ارجاع در مدل‌های زبانی بزرگ با یادگیری تقویتی (GRPO)

پیاده‌سازی و توسعه مقاله **Reducing Citation Hallucinations in Large Language Models** (Rushank Goyal، دانشگاه استنفورد — نسخه PDF مقاله در پوشه `docs/` قرار دارد).

در این پروژه علاوه بر بازتولید روش مقاله اصلی (**Existence-Only GRPO**)، برای حل محدودیت اصلی مقاله در بخش‌های ۴.۶ و ۶ (ارجاع به مقالات واقعی اما نامرتبط)، معیار **ارتباط معنایی منبع (Relevance-Aware RLVR)** به تابع پاداش اضافه شده است.

## تابع پاداش

در مقاله اصلی (معادله ۱):
$$R_{\text{exist}} = \frac{N_{\text{valid}} - 2 N_{\text{invalid}}}{N} - 0.1 \frac{k}{|S|}, \qquad R = -1 \;\text{اگر}\; N = 0$$

در نسخه توسعه‌یافته، به هر ارجاع معتبر امتیاز ارتباط معنایی $\text{rel}_i \in [0, 1]$ (مقایسه پرسش و جمله ادعا با عنوان و چکیده واقعی مقاله در OpenAlex/CrossRef) داده می‌شود:
$$R_{\text{rel}} = \frac{\sum_{i \in V_{\text{valid}}} \big((1 - \lambda) + \lambda \cdot \text{rel}_i\big) - 2 N_{\text{invalid}}}{N} - 0.1 \frac{k}{|S|}$$

با قرار دادن $\lambda = 0$ دقیقاً تابع پاداش مقاله اصلی به دست می‌آید و بازه پاداش همچنان در $[-2.1, +1.0]$ ثابت می‌ماند.

## ساختار پوشه‌ها

- `docs/`: نسخه PDF مقاله مرجع (`Reducing_Citation_Hallucinations_Goyal.pdf`)
- `configs/presets.yaml`: تنظیمات آماده برای کارت‌های T4، L4 و A100
- `src/parser.py`: استخراج لیست مراجع و ارجاعات درون‌متنی (`[1]`، `[1-3]`)
- `src/verifier.py`: اعتبارسنج قطعی مبتنی بر CrossRef و OpenAlex با کش داخلی و مسیر سریع DOI
- `src/relevance.py`: محاسبه ارتباط معنایی مرجع با سؤال و جمله ادعا
- `src/reward.py`: محاسبه پاداش و اتصال به `GRPOTrainer`
- `src/data.py`: بارگذاری و فیلتر داده‌های `COVID-QA` و `MedAESQA`
- `src/train_grpo.py`: آموزش GRPO با LoRA / QLoRA
- `src/evaluate.py`: ارزیابی مدل روی MedAESQA
- `src/audit.py`: ممیزی ۶بخشی ضد Reward Hacking، آزمون $z$ و تحلیل رفتاری
- `src/visualize.py`: رسم نمودارهای تحلیلی
- `notebooks/`: سه نوت‌بوک مرحله‌به‌مرحله برای اجرا در Google Colab و Kaggle
- `tests/test_pipeline.py`: تست‌های واحد (`pytest`)

## اجرای سریع در Google Colab

```bash
!git clone https://github.com/ArsinShaabani/citation-hallucination-rlvr.git
%cd citation-hallucination-rlvr
!pip install -q -r requirements.txt
!pytest -v tests/test_pipeline.py
```

پس از نصب، نوت‌بوک‌های `01` تا `03` در پوشه `notebooks/` را به ترتیب اجرا کنید.
