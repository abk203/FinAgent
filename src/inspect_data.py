
import json

with open("data/raw/test.json", "r") as f:
    data = json.load(f)

print("Total questions:", len(data))

example = data[0]

print("\nID:")
print(example["id"])

print("\nQuestion:")
print(example["qa"]["question"])

print("\nCorrect answer:")
print(example["qa"]["answer"])

print("\nNumerical answer:")
print(example["qa"]["exe_ans"])

print("\nCalculation program:")
print(example["qa"]["program"])

print("\nRelevant evidence:")
print(json.dumps(example["qa"]["gold_inds"], indent=4))

print("\nFinancial table:")
for row in example["table"]:
    print(row)
