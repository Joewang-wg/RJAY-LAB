# Model Artifacts

此目錄存放可重現的模型產物。每次訓練應使用獨立版本目錄，例如：

```text
models/
└── CNN_TAIEX_2000_2004_v1/
    ├── model.keras
    ├── scaler.json
    ├── config.json
    ├── predictions_train.csv
    ├── predictions_test.csv
    └── report.md
```

目前尚無已保存的 CNN 權重。不要把探索性試跑的報告誤認為已保存模型。
大型或二進位模型檔應先確認 GitHub 檔案大小與版本管理方式，再決定直接提交或使用 Git LFS / Release。
