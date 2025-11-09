# MiMo-Tokenizer-Trainer

## requirement

pip install requirements.txt

## stage1
accelerate launch --config_file config/acclerate/accelerate_config_zero2.yaml trainer/trainer_stage1.py  -c config/stage1.json

## stage2
accelerate launch --config_file config/acclerate/accelerate_config_zero2.yaml  trainer/trainer_stage2.py -c config/stage2.json


more details please check code, just an example for personal experiment.