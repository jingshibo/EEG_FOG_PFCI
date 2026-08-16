#!/usr/bin/env node
import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

function colName(n) {
  let name = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    name = String.fromCharCode(65 + rem) + name;
    n = Math.floor((n - 1) / 26);
  }
  return name;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    const next = text[i + 1];
    if (quoted) {
      if (ch === '"' && next === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch !== "\r") {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((v) => v !== ""));
}

async function writeSheet(workbook, sheetName, rows) {
  const sheet = workbook.worksheets.add(sheetName);
  if (!rows.length) return;
  const width = Math.max(...rows.map((r) => r.length));
  const normalized = rows.map((r) => [...r, ...Array(width - r.length).fill("")]);
  const range = `A1:${colName(width)}${normalized.length}`;
  sheet.getRange(range).values = normalized;
}

async function main() {
  const root = process.argv[2] || ".";
  const outPath = process.argv[3] || path.join(root, "manuscript", "PFCI_results_tables.xlsx");
  const tablesDir = path.join(root, "manuscript", "tables");
  const workbook = Workbook.create();

  await writeSheet(workbook, "README", [
    ["PFCI manuscript result tables"],
    ["Generated from existing result CSV files; no experimental numbers are hand-entered."],
    ["Use CSV/Markdown files in manuscript/tables for exact traceability."],
    ["Workbook purpose", "Convenience copy for manuscript and supplementary-table drafting."],
  ]);

  const tables = [
    ["Table_Index", "Table_index.csv"],
    ["Dataset_Audit", "Table_1_dataset_audit_by_recording.csv"],
    ["Primary_Temporal", "Table_2_primary_temporal_results.csv"],
    ["Robustness", "Table_3_robustness_validation.csv"],
    ["Artifact_Controls", "Table_4_artifact_controls.csv"],
    ["Components", "Table_5_components_and_specificity.csv"],
    ["Power_Decode_Reliability", "Table_6_power_decoding_reliability.csv"],
    ["Evidence_Strength", "Table_7_claim_evidence_strength.csv"],
    ["Figure_Source_Map", "Table_8_figure_source_map.csv"],
    ["Raw_EEG_Validation", "Table_9_raw_eeg_validation.csv"],
    ["JNE_Engineering", "Table_10_jne_engineering_validation.csv"],
    ["JNE_Hard_Experiments", "Table_11_jne_hard_experiments.csv"],
    ["JNE_Event_Level", "Table_12_jne_event_level_engineering.csv"],
    ["Runtime_Audit", "Table_13_jne_runtime_reproducibility_audit.csv"],
    ["JNE_Main_Figures", "Table_14_jne_main_figure_map.csv"],
    ["JNE_Defensive", "Table_15_jne_defensive_validations.csv"],
    ["JNE_Supp_Figures", "Table_16_jne_supplementary_figure_map.csv"],
    ["JNE_Text_Layout", "Table_17_jne_main_text_layout_plan.csv"],
  ];

  for (const [sheetName, fileName] of tables) {
    const text = await fs.readFile(path.join(tablesDir, fileName), "utf8");
    await writeSheet(workbook, sheetName, parseCsv(text));
  }

  const check = await workbook.inspect({
    kind: "table",
    range: "Primary_Temporal!A1:J8",
    include: "values",
  });
  console.log(check.ndjson);

  const errors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 50 },
    summary: "formula error scan",
  });
  console.log(errors.ndjson);

  await fs.mkdir(path.dirname(outPath), { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(outPath);
  console.log(`Workbook written to ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
