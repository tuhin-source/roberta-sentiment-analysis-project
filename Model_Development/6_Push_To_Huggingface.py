from huggingface_hub import login, create_repo, upload_folder

# 1. Login (you will paste your HF token)
login()

# 2. Create repo on Hugging Face (only runs if repo doesn't exist)
create_repo(
    repo_id="Tuhin20/roberta-sentiment-finetuned-final",
    repo_type="model",
    exist_ok=True
)

# 3. Upload your entire model folder directly
upload_folder(
    folder_path="C:/Hugging_Face/1_Sentiment_Analysis_RoBerta/roberta-sentiment-finetuned-final",
    repo_id="Tuhin20/roberta-sentiment-finetuned-final",
    repo_type="model"
)

print("🎉 Upload complete!")
