import pandas as pd

def load_data(path="../data/CO2 Emissions_Canada.csv"):
    df = pd.read_csv(path)

    # Select only useful columns
    df = df[[
        "Engine Size(L)",
        "Cylinders",
        "Fuel Consumption Comb (L/100 km)",
        "CO2 Emissions(g/km)"
    ]]

    # Rename for easier access
    df.rename(columns={
        "Engine Size(L)": "engine_size",
        "Cylinders": "cylinders",
        "Fuel Consumption Comb (L/100 km)": "fuel_consumption",
        "CO2 Emissions(g/km)": "co2_emission"
    }, inplace=True)

    return df

if __name__ == "__main__":
    data = load_data()
    print("Dataset loaded ✅")
    print(data.head())
