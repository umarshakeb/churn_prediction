import great_expectations as gx
import pandas as pd

df = pd.read_csv(r"data/churn.csv")

context = gx.get_context()
batch = (
    context.data_sources.add_pandas("churn_ds")
    .add_dataframe_asset("churn_asset")
    .add_batch_definition_whole_dataframe("churn_batch")
    .get_batch({"dataframe" : df})
)

suite = gx.ExpectationSuite("churn_suite")
suite.add_expectation(gx.expectations.ExpectTableRowCountToBeBetween(min_value=0, max_value=None))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(column="Age", min_value=18, max_value=100))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(column="Tenure", min_value=0))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeBetween(column="Total Spend", min_value=0))
for col in ["CustomerID", "Churn"]:
    suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=col))
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="Gender", value_set=["Male", "Female"]))
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToBeInSet(
        column="Subscription Type", value_set=["Basic", "Standard", "Premium"]
    )
)
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToBeInSet(
        column="Contract Length", value_set=["Monthly", "Quarterly", "Annual"]
    )
)
suite.add_expectation(gx.expectations.ExpectColumnValuesToBeInSet(column="Churn", value_set=[0.0, 1.0]))

result = batch.validate(suite)
print("Passed :", result.success)
for r in result.results:
    if not r.success:
        print(r.expectation_config.type, r.expectation_config.kwargs, r.result)

