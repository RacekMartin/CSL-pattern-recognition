# CSL-pattern-recognition
Project for my bachelors thesis - sign language pattern recognition and generating subtitles.

I have already contacted multiple people and organisations within Czech republic to get access to
video data. I'm currently working on pattern recognising script for both camera and video input,
so I can respond to theirs possitive feedback on my emails.

People / organisations  I tried contacting
- Marek Hruz
- Jan Fikejs
- UNB
- CUN
- Alfons
- VOS
- SNNCR
- trojzmer
- Sweet potatoes on the way
- Markét Lundáková
- doc. Ing. Jiří Krejsa, Ph.D
- divadlo Barka
- Snajder
- Alfons
- Tichá Linka
- Tichý svet
- Pavel Kucera
- JAMU
- Miroslav Hanko
- Kamila z trojrozmeru

Pozitivne odpovede:
- Marketa recorded the videos and sent them
- Kamila seems to be willing to help but isnt really eager to
- One person from alfons will participate on my recordings during Januray

Here are some usefeull links I came across so far whilst finalising my scripts:
https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision
https://developers.google.com/edge/mediapipe/solutions/tasks
https://www.npmjs.com/package/@mediapipe/tasks-vision
https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python
https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python
https://developers.google.com/edge/mediapipe/solutions/setup_python

Code examples:
https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb
https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/face_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Face_Landmarker.ipynb

Kristy videos:
https://www.youtube.com/watch?v=OdVza4DcGAE&list=PL2ELPJf0cPwfrUMHc1EKJeUegVtsD78Fy
https://www.youtube.com/watch?v=hFuf5L15u2o&list=PL2ELPJf0cPwfrUMHc1EKJeUegVtsD78Fy

Comunity:
https://groups.google.com/g/mediapipe
https://stackoverflow.com/questions/tagged/mediapipe

Literature:
https://ubn.ff.cuni.cz/ustav/lide/zamestnanci/mgr-andrea-hudakova-ph-d/

Tutorials I got my inspiration from:
https://www.youtube.com/watch?v=doDUihpj6ro&t=152s
https://www.youtube.com/watch?v=wa2ARoUUdU8

Proof of exissting fingerspelling applicatsaion:
https://www.webbyawards.com/crafted-with-code/fingerspelling-with-machine-learning/

Google's Kaggle project with most refined dataset on ASL:
https://www.kaggle.com/competitions/asl-fingerspelling
https://www.kaggle.com/competitions/asl-fingerspelling/writeups/darragh-dieter-1st-place-solution-improved-squeeze

MUNI's dictio web app:
https://www.dictio.info/cs/translate/czj/text/q?slovni_druh=finger

CNN course by 3blue1brown:
https://www.3blue1brown.com/?topic=neural-networks&lesson=neural-networks

https://www.youtube.com/watch?v=AsNTP8Kwu80
https://www.youtube.com/watch?v=YCzL96nL7j0

Interesting websites
https://www.pomuckyproneslysici.cz/online-kurz-znakoveho-jazyka-1-lekce-prstova-abeceda-na-dve-ruce-a/

Theatre Barka:
https://divadlobarka.cz

Tichy svet:
https://www.tichysvet.cz/kontaktni-mista/brno

Ticha linka:
https://www.tichalinka.cz/kontakt

scikit learn:
https://scikit-learn.org/stable/getting_started.html
https://scikit-learn.org/stable/glossary.html#term-fit
https://scikit-learn.org/stable/auto_examples/model_selection/plot_confusion_matrix.html

PyTorch:
https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTM.html#torch.nn.LSTM

The data will be stored as .npz format instead of plain .txt. or common .npy. 
.npz is a ZIP archive which contains multiple NumPt arrays with different names.
These will contain data like: timestamp_ms, landmarks coords, handedness_score,
width, height, fps.

For each participant I will create a CSV record to store necessary metadata such as
gender, age, whether this person is hearing impaired/expert/beginner, handedness,
answers on my questionaire.

For each video I will create a CSV record to store information such as participnat_ID,
resolution, handedness, whether the video is mirrored, resolution, fps etc.

I'm not totally sure how this works, but based on NaN landmark coordinates I can
segment the video to individual character signings.

*** Porovnania, ktore zahrnut do prace:
- normalizacia podla vzdialenosti oci vs ramien
- model natrenovany s landmarkmi tvare vs bez - toto robit nebudem lebo respondenti neotvaraju usta pri znakovani
- dosiahnuta presnost obojrucnej abecedy vs jednorucnej u Snajdera
- Transformer vs LSTM -> transformer pada, mam malo dat, Claude navrhol nejaky jednoduchy transformer
- predtrenovanie na amateroch + finetuning na profikoch vs bez predtrenovania -> jednoduchy transformer
- predtrenovanie na ASL vs finetuning na profikoch vs bez predtrenovania -> Kaggle ASL dataset, profikov nemam iba 
  mix amaterof a mierne pokrocilych
- zistenie ci augumentovane data priniesli presnost alebo ju praveze znizili

It might be a good idea to mention bachelor thesis documentation Google's SignGemma model
Čo to je: model, nie dataset. Google ho predstavil 28. mája 2025 ako súčasť rodiny modelov Gemma a model prekladá
znakový jazyk do hovoreného textu. Hoci bol trénovaný na viacerých jazykoch, testovaný a optimalizovaný bol hlavne na
americkú znakovú reč (ASL) a angličtinu. Podľa článkov používa vision transformer, ktorý sleduje pohyby a tvary rúk
aj výraz tváre.

Dolezite zistenie:
Deti sa ucia znakovat z pohladu dominantnej ruky. Nie je preto finalny faktor to, aby clovek, s ktorym komunikujes videl
znak tak ako by ho napisal na papier. Preto mozu pravaci alebo lavaci niektore znaky pre daneho cloveka zobrazit zrkadlovo.

Okrem foriem normalizacii ktore som pouzil vo funkcii frame_features som este pri MLP a LSTM pouzil toto:
Pri neuronovych sietach sa pred backpropagation pocita gradient descend. Ten na vstupe pouziva hodnoty a vahy.
Ked sa vsak prst v zavislosti od zapestia pohne ked aj signifikantne, moze ist o zmenu na vstupe o 0,3.
Ked sa vsak pohne cela ruka oproti stredu ramien, tak moze ist o zmenu hodnoty na vstup o 2.6. Tym by sa gradienty
pocitali nerovnomerne. Preskaloval som preto vsetky hodnoty ne jendu uroven pomocouu priemeru a smerodatnej ochylky
cez vsetkych 86 features.

LSTM zistenia
MLP a LSTM modely som trenoval na malom datasete ludi, ktori odznakovali iba par znakov. Sice LSTM dosiahol lepsie 
vysledky pri dynamickych znakoch, no vsimol som si, ze velmi velku rolu hra pozicia ukazaneho znaku. Ked som znak C 
ukazal presne v strede hrudnika, tak bol spravne klasifikovanz s confidency circa 80 %. Ked som vsak tento znak ukazal
mierne vpravo, teda tak ako mi je to prirodzene, tak bol identifikovany ako uplne iny znak - R.
Toto ma zakocilo pretoze pre ukazanie C clovek potrebuje iba jednu ruku, zatial co pre R obe. Tieto znaky nvyse vyzeraju
uplne inak. Dospel som k teorii, ze to moze byt sposobene moc malym datasetom, pricom siet sa naucila naozaj konkretne
dataily. Myslim ze pri vacsej vzorke ludi by sa tieto imperfections stratili, uvidime po dokonceni zberu datasetu.

Nebudem testovat tvar respektive pery. Vo videach od skusenych signerov: marketa, kristy, dictio, vsetci pro znakovani
abecedy otvaraju prislusne aj usta. Tychto videi mam vsak malo a z dobrovolnikov to nikto nerobil, ani pri znaku CH,
pri ktorom som ich vyslovene vyzyval, aby to robili. Ak to neskor uzname za vhodne, tak to mozeme otestovat, ale mam
vela napadov, nad ktorymi ma zmysel vykonavat experimenty a su omnoho prinosnejsie. Spomenul by som ale v praci, preco
som sa rozhodol tento krok neurobit.

Niektore varianty znakov som prebral od Markety, ktoru mozno povazovat za najmenej doveryhodny zdroj, kedze nemam
ziadne informacie o jej konkretnymi skusenostami so znakovanim. Vsimol som si vsak, ze existuju vseobecne 2 sposobz ako
pri prstovej abecede CZJ spravit dlzen. Niektore z tychto variant chybali pri dictiu aj ked mali staticku verziu alebo
prave naopak. Rovnako som si vsimol aj pri amateroch ale aj pri videach ci uz z dictia, youtube alebo markety, ze sem
tam sa stane ze pravak ukaze znak tak, akoby som pvoedal, ze ho ukaze lavak alebo naopak. CZJ nie je kodifikovany
jazyk. Preto tuto variantu znaku, povazujem za spravnu a urcite by jej znakujuci clovek pochopil.

## How to run the scripts

All commands are run from the repository root with the venv active. `[...]` = optional.

### Recording and extraction
```powershell
# Find camera indices and their real fps (no parameters)
python scripts\recording\camera_check.py

# Quick webcam test of MediaPipe detection (no parameters, q = quit)
python scripts\demo\landmark_detection_test_script.py

# Record 3 cameras (SPACE = next sign, r = redo, q = quit)
python scripts\recording\record_new.py --participant F01 --session 1
#   --mode kolo|slova|dodatok   alphabet and numbers (default) / words / selected signs
#   --signs S Š Q --repeat 3    only with --mode dodatok
#   --cams 1 0 2                camera indices: center left right
#   --videos-dir E:\...         where to save the videos
#   --allow-missing             test with fewer cameras

# Old recording protocol (R01-R08)
python scripts\recording\record_old.py --participant R01 --session 1 [--cams 1 0 2] [--seconds 60]

# Landmarks extraction from videos, produces: (.npz), recordings.csv, segments.csv
python scripts\extraction\landmarks_extraction.py
#   --participant F01      only one person
#   --camera stred         stred | lava | prava
#   --videos-dir E:\...    where the videos are
#   --output-dir E:\...    where landmarks and CSV files go (default: data)
#   --workers 2            videos processed at once
#   --dry-run              only count the work and estimate the time
#   --overwrite            extract again even if .npz exists
#   --full                 every frame, not only around the signs

# Show what is inside one .npz file
python -c "import numpy as np; d = np.load('data/landmarks/R01_kolo1_stred.npz'); [print(k, d[k].shape) for k in d.files]"
```

### Models
```powershell
# Check timing of the signs in the segmentation windows
python scripts\demo\check_windows.py [--prefix R]

# MLP: train, evaluate, save models\mlp_v1.joblib
python scripts\demo\train_mlp.py

# MLP predictions -> results\mlp.csv (for graph comparison in jupyter nb)
python scripts\demo\export_mlp.py

# LSTM: train and evaluate (needs a GPU), stores output into results\, models\
python scripts\demo\train_lstm.py --prefix R
#   --pooling mean|last    how the sign is summarised (default mean)
#   --end-trim 10          cut frames off the end of each window
#   --mirror --reverse     augmentation (left-handed, hacek both ways)
#   --epochs 60            training length
#   --max-folds 1          quick test on one person
#   --allow-cpu            run without a GPU

# All experiments at once (on SOPHIE, inside tmux)
bash scripts/demo/run_all.sh
```

### Demos and results
```powershell
# Live demo, MLP (q = quit)
python scripts\demonstration\live_demo_mlp.py

# Live demo, LSTM (SPACE = show a sign, q = quit); model name from models\ is optional
python scripts\demonstration\live_demo_lstm.py [lstm_mean_trim0_mirror_reverse.pt]

# Graphs comparing MLP and LSTM
jupyter notebook notebooks\porovnanie_modelov.ipynb
```

### SOPHIE and TMUX
```powershell
# WSL Ubuntu login
ssh -i ~/.ssh/bp-vut xracekm00@sophie1.fit.vutbr.cz

# Poweshell login
ssh -i $env:USERPROFILE\.ssh\bp-vut xracekm00@sophie1.fit.vutbr.cz

# TMUX new session
tmux new -s <name>

# TMUX session reconnect
tmux attach -t <name>

# Run scripts inside TMUX
cd ~/bakalarka
source venv/bin/activate
python scripts/demonstration/<script_name>

```
Skratkou ctrl+b sa stanie nieco ako ked vo VIM zadas dvojbodku. Po stlaceni pismena D sa odpojis (dettach).
To ze si v TMUXE vidis zelenym pasikom dole.

