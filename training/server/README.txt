Навчання голосу Ярослава Стецька (RVC) на сервері з Jupyter
=============================================================

1. Завантаж у Jupyter ДВА файли в одну папку:
     stetsko_rvc.zip
     START_HERE.ipynb
2. Відкрий START_HERE.ipynb і виконай клітинки 1 і 2.
3. Навчання йде у фоні кілька годин. Прогрес — клітинка 3.
4. Коли STATUS: DONE — клітинка 4: тестові записи + results.zip.

Без Jupyter (з терміналу сервера):
     unzip stetsko_rvc.zip && cd stetsko_rvc
     nohup bash run_server.sh > train.log 2>&1 &
     tail -f train.log

Що всередині архіву:
  run_server.sh            — увесь цикл: venv -> Applio -> preprocess -> extract -> train -> index -> тест -> results.zip
  applio-3.7.1.tar.gz      — Applio 3.7.1 (RVC), скрипт написаний під його CLI
  dataset/stetsko/*.flac   — 377 фрагментів, ~55 хв голосу (Архів ОУН, фонд 31, aoun_031_001_0011_01)
  test_inputs/*.wav        — фрази українського TTS для перевірки результату

Вимоги: Linux, NVIDIA GPU 8+ ГБ (Volta і новіші; старші — автоматично збірка PyTorch cu126),
інтернет (pip, Python 3.12 через uv, моделі з HuggingFace), ~25 ГБ місця. sudo не потрібен.

Результат (results.zip):
  results/models/stetsko.pth, stetsko.index  — фінальна модель (-> backend/models/rvc/stetsko/ у LiveTalk)
  results/models/stetsko_<N>e_*.pth          — останні 4 збережені епохи
  results/tests/<епоха>e_pitch<0|2>_*.wav    — тестові записи для вибору найкращої епохи
