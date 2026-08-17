from utils import lm_test_df, lm_train_df, df, train_df, test_df, small_batch_df, big_batch_df, summarize_dataset


if __name__ == "__main__":

    # df = pd.concat([lm_train_df, big_batch_df], axis=0).reset_index(drop=True)
    # df = df.drop_duplicates()
    # stats = summarize_dataset(df)
    # for item in stats.values():
    #     print(item, "\n")
    
    # Example of how to show the dataset summary
    stats = summarize_dataset(lm_test_df)
    for item in stats.values():
        print(item, "\n")