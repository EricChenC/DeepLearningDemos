Transformer Architecture

<img width="540" height="716" alt="image" src="https://github.com/user-attachments/assets/d6e914ac-d337-4438-b222-4166f541026c" />


Multi-Head Attention

<img width="277" height="371" alt="image" src="https://github.com/user-attachments/assets/dbfe77f7-01ff-4f3a-ad7e-46b2017a6007" />


Scaled Dot-Product Attention

<img width="276" height="347" alt="image" src="https://github.com/user-attachments/assets/af53e567-5ce2-42e1-a1c7-5edded50f50e" />

Training streams the `FradSer/OpenSubtitles-en-zh-cn-20m` dataset instead of
loading all sentence pairs into memory. It uses UTF-8 byte tokens, so it does
not need a separate vocabulary-building pass. Run `Trainer.py` to train one
pass over the training split; set `max_samples` in the `train` call for a
smaller experiment. The model has a maximum sequence length of 500 tokens.

Training uses the Transformer learning-rate schedule with a 4,000-step warmup;
set `warmup_steps` in `train` to change the warmup duration.

Training uses all CUDA GPUs visible to PyTorch when more than one is available.
The checkpoint at `save_path` is atomically updated after each completed epoch
and includes the optimizer state. Training automatically resumes from that
checkpoint if it exists; set `resume_from` to load a different checkpoint.
The `epochs` argument is the total target epoch count, including epochs already
recorded in the checkpoint.
