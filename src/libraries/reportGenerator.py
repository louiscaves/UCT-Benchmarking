from fpdf import FPDF
import json
import os 


os.chdir(os.path.dirname(os.path.abspath(__file__)))

with open('../data/raw_results.json', 'r') as file:
    data = json.load(file)
    assoc = data.get("association_results")
    binary = data.get("binary_results")
    regres = data.get("regression_results")
    fit_ref = data.get("fit_ref_results")
    fit_cand = data.get("fit_cand_results")

    #print(assoc)


title = 'UCTP Benchmark Results'




pdf = FPDF()
pdf.add_page()
pdf.set_title(title)
pdf.set_author('Binyamin Stivi')
pdf.set_margins(left=25.4, top=25.4, right=25.4)


pdf.set_font('Times','B',16)
pdf.cell(0,10,'UCTP Benchmark Results', ln=True, align='C')


##### ORBIT ASSOCIATION
# Set column width
col_width = pdf.w / 4  # Adjust as needed
row_height = 10

# Table headers
pdf.set_font("Times", style="B", size=12)
pdf.cell(col_width, row_height, "Associated Orbits", border=1)
pdf.cell(col_width/1.5, row_height, "Number of Orbits", border=1)
pdf.ln(row_height)

# Reset font
pdf.set_font("Times", size=12)

# Add data rows
for key, value in assoc.items():
    pdf.cell(col_width, row_height, str(key), border=1)
    pdf.cell(col_width/1.5, row_height, str(value), border=1)
    pdf.ln(row_height)


##### BINARY OBSERVATION METRICS
# Set column width
col_width = pdf.w / 4  # Adjust as needed
row_height = 10


x_labels = ["Positive", "Negative"]
y_labels = ["Positive", "Negative"]

# Table headers
pdf.set_font("Times", style="B", size=12)
pdf.cell(col_width, row_height, "", border=1)

for label in x_labels:
    pdf.cell(col_width, row_height, label, border=1, align="C")
pdf.ln()


print(binary[0])
#pdf.cell(col_width, row_height, binary(2), border=1)

# Reset font
pdf.set_font("Times", size=12)

# Add data rows

pdf.output('report.pdf', 'F')
