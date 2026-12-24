from lfx.custom import Component
from lfx.io import DataFrameInput, Output
from lfx.schema.message import Message


class TonBatchReport(Component):
    display_name = "TON Batch Report"
    description = "Показывает проверенные числа MCP и комментарии Batch Run для каждого периода."
    icon = "Table"
    name = "TonBatchReport"
    inputs = [DataFrameInput(name="rows", display_name="Processed periods", required=True)]
    outputs = [Output(name="report", display_name="Report", method="format_report")]

    def format_report(self) -> Message:
        lines = ["Пакетная проверка TON"]
        for row in self.rows.to_dict(orient="records"):
            count = int(row["transaction_count"]) if row["status"] == "covered" else "—"
            review = next((line.strip() for line in row["review"].splitlines() if line.strip()), "")
            lines.append(
                f"{int(row['number'])}. [{row['start_utc']}, {row['end_utc']}): "
                f"{row['status']}, транзакций: {count}.\n   {review}"
            )
        return Message(text="\n\n".join(lines))
