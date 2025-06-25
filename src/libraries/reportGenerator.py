from fpdf import FPDF
import json
import os 


os.chdir(os.path.dirname(os.path.abspath(__file__)))

with open('../data/raw_results.json', 'r') as file:
    data = json.load(file)
    assoc = data.get("association_results")
    binary = data.get("binary_results")[0]
    regres = data.get("regression_results")
    fit_ref = data.get("fit_ref_results")
    fit_cand = data.get("fit_cand_results")

    #print(assoc)

title = 'UCTP Benchmark Results'

test = regres[1]
print(test)
pdf = FPDF()

pdf.add_page()
pdf.set_title(title)
pdf.set_author('Binyamin Stivi')
pdf.set_margins(left=25.4, top=25.4, right=25.4)



# Set fill color to red (RGB)
pdf.set_fill_color(0, 6, 65)

# Draw filled rectangle at (x=0, y=0), width=210mm (A4), height=20mm
pdf.rect(x=0, y=0, w=210, h=25, style='F')  # 'F' means filled

pdf.set_font('Times','B',18)
pdf.set_text_color(255, 255, 255)  # White text
pdf.cell(0,8,'UCTP Benchmark Results', ln=True, align='C')


pdf.image("Reverse_IH-Horizontal_VT-ARC.png", x=5, y=5, w=50)
pdf.image("SSC logo.png", x=170, y=3, w=12)
pdf.image("TAB_LAB_invert_1.png", x=185, y=3, w=20)
pdf.image("sean_explains.png", x=10, y=20, w=20)
pdf.ln(15)  # ← Adds 15 units of vertical space

##### ORBIT ASSOCIATION
pdf.set_text_color(0, 0, 0)  # White text
# Set column width
col_width = pdf.w / 4  # Adjust as needed
row_height = 10

# Table headers
pdf.set_font("Times", style="B", size=12)
pdf.cell(col_width, row_height, "Associated Orbits", border=1, align="C")
y1 = pdf.get_y()

pdf.cell(col_width/1.5, row_height, "Number of Orbits", border=1, align="C")
pdf.ln(row_height)

# Reset font
pdf.set_font("Times", size=12)

# Add data rows
for key, value in assoc.items():
    pdf.cell(col_width, row_height, str(key), border=1, align="C")
    pdf.cell(col_width/1.5, row_height, str(value), border=1, align="C")
    pdf.ln(row_height)

x1 = pdf.get_x()



##### BINARY OBSERVATION METRICS

x2 = x1 + 90
y2 = y1
# Set column width
col_width = pdf.w / 10  # Adjust as needed
x_labels = ["Positive", "Negative"]

# Table headers
pdf.set_font("Times", style="B", size=12)
pdf.set_xy(x2, y2)
pdf.cell(col_width, row_height, "", border=1)
for label in x_labels:
    pdf.cell(col_width, row_height, label, border=1, align="C")    
pdf.ln(row_height)
pdf.set_x(x2)
pdf.cell(col_width, row_height, "True", border=1, align="C" )
pdf.cell(col_width, row_height, str(binary["TruePositives"]), border=1, align="C")
pdf.cell(col_width, row_height, str(binary["TrueNegatives"]), border=1, align="C")
pdf.ln(row_height)
pdf.set_x(x2)
pdf.cell(col_width, row_height, "False", border=1, align="C" )
pdf.cell(col_width, row_height, str(binary["FalsePositives"]), border=1, align="C")
pdf.cell(col_width, row_height, str(binary["FalseNegatives"]), border=1, align="C")


##### REGRESSION RESULTS
pdf.set_font("Times", style="B", size=6)
pdf.set_xy(10,90)

Regr_label = ["Mahalanobis","MD P-Score",
              "Pos. Error Norm", "Vel. Error Norm","Total Bias", "NEES", "NEES P-Score"]
pdf.set_x(pdf.l_margin)
pdf.cell(col_width/2, row_height, "Orbit", border=1)
for label in Regr_label:
    pdf.cell(col_width, row_height, label, border=1, align="C")    
pdf.ln(row_height)
number = len(regres)
for x in range(number):
    pdf.cell(col_width/2, row_height, str(x + 1), border=1, align="C")
    regres_current = regres[x]
    pdf.cell(col_width, row_height, str(regres_current["Mahalanobis Distance"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["MD P-Score"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["Position Error Norm"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["Velocity Error Norm"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["Total Bias"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["NEES"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(regres_current["NEES P-Score"]), border=1, align="C")


    pdf.ln(row_height)




pdf.output('report.pdf', 'F')
