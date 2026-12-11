
model_name=iTransformer
des='iTrans'
python3 -u run.py \
  --task_name Dalec \
  --is_training 1 \
  --root_path /data \
  --data_path dhf.csv \
  --model_id dhf \
  --model $model_name \
  --data DHF \
  --features D\
  --seq_len 56 \
  --label_len 6 \
  --pred_len 28 \
  --e_layers 1 \
  --factor 3 \
  --enc_in 5 \
  --dec_in 321 \
  --c_out 321 \
  --des $des \
  --batch_size 4 \
  --itr 1 \
  --forcast_v 4 \
  --p_learning_rate 0.0001 \
  --patch_len 7 \
  --lambda_phy 1000\
  --r_learning_rate 0.0001\
  --train_epochs 10\





