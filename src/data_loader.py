from datasets import load_dataset

def load_astronomical_data():

    data = load_dataset("hoangbang/star-galaxy-quasar-classification")

    training_data = data["train"].to_pandas()

    return training_data