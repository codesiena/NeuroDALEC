export CUDA_VISIBLE_DEVICES=1

model_name=TimeXer
des='Timexer-Dnewnep'

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path /dalec/data \
  --data_path dhf.csv \
  --model_id dhf \
  --model $model_name \
  --data DHF \
  --features D\
  --seq_len 12 \
  --label_len 6 \
  --pred_len 6 \
  --e_layers 1 \
  --factor 3 \
  --enc_in 5 \
  --dec_in 321 \
  --c_out 321 \
  --des $des \
  --batch_size 4 \
  --itr 1 \
  --forcast_v 3\
  --p_learning_rate 0.1\
  --patch_len 6



