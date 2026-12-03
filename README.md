# Лабораторні роботи з інтелектуального аналізу даних

Репозиторій містить виконані лабораторні роботи з курсу «Інтелектуальний аналіз даних та моделювання кризових явищ» (варіант 18).

Локальні матеріали підготовлено для публікації як персональний fork [вихідного репозиторію викладача](https://github.com/maxvonlancaster/ida-labs). Вихідні файли умов збережено окремо від виконаних робіт. Структуру й підхід до оформлення звірено з [прикладом студентського fork](https://github.com/RoomToom/ida-labs).

## Структура

- `assignement-1.ipynb`–`assignement-4.ipynb` — вихідні умови з репозиторію курсу.
- `lab1_solution.ipynb`, `lab1_solution.py` — розв’язання: scraping, API, пошук за датою, візуалізація погоди, імпутація та масштабування.
- `lab2_solution.ipynb`, `lab2_solution.py` — розв’язання: очищення текстів, TF-IDF, cosine similarity та теплові карти.
- `lab3_solution.ipynb`, `lab3_solution.py` — розв’язання: три регресії та дві класифікації.
- `lab4_solution.ipynb`, `lab4_solution.py` — розв’язання: EDA, прогноз Telco churn, добір параметрів і тест McNemar.
- `resources/` — початкові файли даних із навчального набору та вибірка для власного текстового аналізу.
- `outputs/labN/` — метрики, матриці, передбачення та JSON-підсумки.
- `figures/labN/` — графіки, збережені окремо для кожної роботи.

## Запуск

Потрібен Python 3.11 або сумісніший. У PowerShell із цього каталогу:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe lab1_solution.py
.\.venv\Scripts\python.exe lab2_solution.py
.\.venv\Scripts\python.exe lab3_solution.py
.\.venv\Scripts\python.exe lab4_solution.py
```

Lab 1 робить запити до відкритих сторінок та GitHub API. Решта робіт використовує локальні CSV/JSON-файли. Ноутбуки можна відкривати в Jupyter із каталогу проєкту; для відтворення результатів у середовищі ноутбука спершу виконайте відповідний Python-скрипт.

## Підсумкові результати

- **Lab 1:** 9 021 символ зі сторінки ЧНУ та 31 327 із Wikipedia; GitHub API повернув JSON. У `Wine_Quality.csv` знайдено 38 пропусків. На validation-перевірці KNNImputer мав найменшу середню MAE серед чотирьох методів (2,005); готовий набір не містить пропусків. Ознаки масштабовано `RobustScaler`.
- **Lab 2:** TF-IDF матриці 10×10 та 18×18. Найбільша парна косинусна схожість у вибірці 18 відгуків — 0,178.
- **Lab 3:** CO₂ — MAE 27,17 г/км, RMSE 35,58, R² 0,679; морозиво — MAE 3,47, RMSE 3,82, R² 0,915; електроспоживання — MAE 11 157,67, RMSE 13 336,14, R² 0,107. Серцевий класифікатор Random Forest: macro F1 0,884; класифікатор відгуків Linear SVC: macro F1 0,380.
- **Lab 4:** медіана tenure — 38 місяців для клієнтів без відтоку та 10 місяців для тих, хто пішов; macro F1 Random Forest (0,727 CV) перевищує baseline лише з tenure (0,618). Після GridSearchCV на validation отримано accuracy 0,793, recall відтоку 0,719, macro F1 0,751, ROC-AUC 0,852. Точний тест McNemar проти Extra Trees дав `p = 0,000157`.

`variant=18` застосовано як seed для випадкових поділів/вибірок і як номер рядка в параметризованому запиті погоди. У тексті умов окремої таблиці варіантів не було. У Lab 4 обрано напрям 1.1 (класифікація Telco Customer Churn) із переліку тем.
