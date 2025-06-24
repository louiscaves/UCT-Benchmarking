from fpdf import FPDF
import json

with open('../data/raw_results.json', 'r') as file:
    data = json.load(file)
    assoc = data.get("association_results")
    print(assoc)


title = 'UCTP Benchmark Results'




pdf = FPDF()
pdf.add_page()
pdf.set_title(title)
pdf.set_author('Binyamin Stivi')
pdf.set_margins(left=25.4, top=25.4, right=25.4)


pdf.set_font('Times','B',16)
pdf.cell(0,10,'UCTP Benchmark Results', ln=True, align='C')



# Set column width
col_width = pdf.w / 4  # Adjust as needed
row_height = 10

# Table headers
pdf.set_font("Times", style="B", size=12)
pdf.cell(col_width, row_height, "Associated Orbits", border=1)
pdf.cell(col_width, row_height, "Number of Orbits", border=1)
pdf.ln(row_height)

# Reset font
pdf.set_font("Times", size=12)

# Add data rows
for key, value in assoc.items():
    pdf.cell(col_width, row_height, str(key), border=1)
    pdf.cell(col_width, row_height, str(value), border=1)
    pdf.ln(row_height)




pdf.output('report.pdf', 'F')
