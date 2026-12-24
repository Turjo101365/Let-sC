"""Writes the result tables of the study and prints a short summary."""

import os

import idsse
import pandas as pd

OUT = os.path.join(idsse.ROOT, "data", "cache", "overfit")


def save(df, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".csv")
    df.to_csv(path, index=False)
    print("wrote", path)


def show(df, by, cols):
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(df.groupby(by, sort=False)[cols].agg(["mean", "std"]).round(3))
