# كاشف الـ SMS Spam (Naive Bayes)

موديل بسيط بيصنّف رسايل الـ SMS لـ **Spam** أو **Ham** (رسالة عادية). بيستخدم **Bag-of-Words** (كلمات + كل كلمتين ورا بعض) مع **Multinomial Naive Bayes**، وكله متجمّع في `Pipeline` واحد ومتحفوظ بـ `joblib`.

النسخة الإنجليزية: [README.md](README.md)

## تشغيل سريع

```bash
pip install -r requirements.txt
python src/predict.py "FREE entry! Text WIN to 80085 now!"
```

## فكرة الموديل

**1. Bayes' Theorem:** بنحسب احتمال إن الرسالة Spam بناءً على الكلمات اللي فيها:

```
P(Spam | words) = P(words | Spam) * P(Spam) / P(words)
```

بنحسبه للـ Spam وللـ Ham ونختار الأعلى.

**2. الـ Naive Assumption:** بنفترض إن كل كلمة مستقلة عن التانية طالما عارفين نوع الرسالة، فالحساب يبقى ضرب بسيط:

```
P(words | Spam) = P(word1 | Spam) * P(word2 | Spam) * ...
```

الافتراض ده مش صح 100%، بس الموديل بيشتغل كويس على النصوص. ومن آثاره إن الاحتمالات بتطلع متطرفة (قريبة من 0 أو 1).

**3. الـ Smoothing (`alpha`):** لو كلمة ماظهرتش في الـ Spam وقت التدريب، احتمالها صفر وتبوّظ الضرب كله. الـ alpha بيضيف رقم صغير لكل عدّاد فمفيش احتمال يبقى صفر. أحسن قيمة طلعت: `alpha = 0.25`.

## إزاي اتعمل

```
رسالة خام ─► Preprocessing ─► CountVectorizer ─► MultinomialNB ─► spam / ham
```

1. **الداتا:** SMS Spam Collection من UCI، فيها 5,574 رسالة، مع حذف المكرر. الداتا غير متوازنة (حوالي 87% Ham)، عشان كده استخدمنا **F1** مش Accuracy.
2. **Preprocessing:** lowercase، مسح كل حاجة غير الحروف والمسافات و`$` و`!`، Tokenization، حذف الـ Stop words، Stemming، وبعدين ضم الكلمات في نص واحد.
3. **Features:** `CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))`. الـ Vocabulary في الموديل ده فيه **37,069** عنصر.
4. **التدريب:** `Pipeline` + `GridSearchCV` على 8 قيم alpha بـ 5-fold cross-validation ومقياس F1.
5. **التقييم:** `train.py` بيفصل 20% للاختبار ويطبع الـ Confusion Matrix. الدرس ذكر النتيجة دي: 889 TN و5 FP و0 FN و140 TP.
6. **الحفظ:** الـ Pipeline كله اتحفظ بـ `joblib`. الملف **مش بيحتوي** كود الـ Preprocessing، عشان كده `predict.py` بينادي `preprocess_message` قبل `model.predict`.

## هيكل الريبو

```
model/spam_detection_model.joblib   الموديل المتدرب
src/preprocessing.py                تنضيف النص (لازم يطابق التدريب)
src/train.py                        التدريب والتقييم والحفظ
src/predict.py                      التوقع على رسايل جديدة
src/upload_model.py                 رفع الموديل على بوابة HTB
tests/test_model.py                 اختبارات
```

## رفع الموديل على HTB

اتصل بالـ VPN وشغّل الـ VM، وبعدين:

```bash
python src/upload_model.py --host <VM-IP>
```

## ملاحظات

- الـ `CountVectorizer` بيتجاهل `$` و`!` والكلمات من حرف واحد افتراضياً. لو عايز تحتفظ بالرموز استخدم `token_pattern=r"[a-z]+|[$!]"` وأعد التدريب.
- ملفات `joblib` فيها Pickle، فماتحمّلش غير ملفات تثق فيها.
