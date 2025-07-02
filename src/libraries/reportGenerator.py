from fpdf import FPDF
import json
import os 
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta


os.chdir(os.path.dirname(os.path.abspath(__file__)))

with open('../data/raw_results.json', 'r') as file:
    data = json.load(file)
    assoc = data.get("association_results")
    binary = data.get("binary_results")[0]
    states = data.get("state_results")
    residual_ref = data.get("residual_ref_results")
    residual_cand = data.get("residual_cand_results")

    #print(assoc)

title = 'UCTP Benchmark Results'


pdf = FPDF()

pdf.add_page()
pdf.set_title(title)
pdf.set_author('Binyamin Stivi')
pdf.set_margins(left=25.4, top=0, right=25.4)


############ TOP PAGE BANNER
# Set fill color to red (RGB)
pdf.set_fill_color(0, 6, 65)
# Draw filled rectangle at (x=0, y=0), width=210mm (A4), height=20mm
pdf.rect(x=0, y=0, w=210, h=25, style='F')  # 'F' means filled

pdf.set_fill_color(195, 41, 44)
pdf.rect(x=0, y=24, w=210, h=5, style='F')  # 'F' means filled

pdf.set_font('Times','B',18)
pdf.set_text_color(255, 255, 255)  # White text
pdf.cell(0,8,'UCTP Benchmark Results', ln=True, align='C')

pdf.image("Reverse_IH-Horizontal_VT-ARC.png", x=5, y=5, w=50)
pdf.image("SSC logo.png", x=170, y=3, w=12)
pdf.image("TAB_LAB_invert_1.png", x=185, y=3, w=20)
pdf.image("sean_explains.png", x=10, y=20, w=20)
pdf.image("TicTac.png",  x=195, y=285, w=5)
pdf.set_text_color(0, 0, 0)  # Black text
pdf.ln(15)  # ← Adds 15 units of vertical space
#TODO: ADD SUBTITLE THAT DEFINES EXACT TYPE OF DATA IN REPORT
##### ORBIT ASSOCIATION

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


##### State RESULTS
pdf.set_font("Times", style="B", size=6)
pdf.set_xy(10,85)


total_table_height = 100  # mm
num_rows = len(states)
row_height = total_table_height / num_rows

State_label = ["Mahalanobis","MD P-Score",
              "Pos. Error Norm", "Vel. Error Norm","Total Bias", "NEES", "NEES P-Score"]
pdf.set_x(pdf.l_margin)
pdf.cell(col_width/2, row_height, "Orbit", border=1, align="C")
for label in State_label:
    pdf.cell(col_width, row_height, label, border=1, align="C")    
pdf.ln(row_height)
number = len(states)
for x in range(number):
    pdf.cell(col_width/2, row_height, str(x + 1), border=1, align="C")
    states_current = states[x]
    pdf.cell(col_width, row_height, str(states_current["Mahalanobis Distance"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["MD P-Score"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["Position Error Norm"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["Velocity Error Norm"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["Total Bias"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["NEES"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(states_current["NEES P-Score"]), border=1, align="C")


    pdf.ln(row_height)


pdf.add_page() ############ NEW PAGE

############ TOP PAGE BANNER
# Set fill color to red (RGB)
pdf.set_fill_color(0, 6, 65)
# Draw filled rectangle at (x=0, y=0), width=210mm (A4), height=20mm
pdf.rect(x=0, y=0, w=210, h=25, style='F')  # 'F' means filled

pdf.set_fill_color(195, 41, 44)
pdf.rect(x=0, y=24, w=210, h=5, style='F')  # 'F' means filled

pdf.set_font('Times','B',18)
pdf.set_text_color(255, 255, 255)  # White text
pdf.cell(0,8,'UCTP Benchmark Results', ln=True, align='C')

pdf.image("Reverse_IH-Horizontal_VT-ARC.png", x=5, y=5, w=50)
pdf.image("SSC logo.png", x=170, y=3, w=12)
pdf.image("TAB_LAB_invert_1.png", x=185, y=3, w=20)
pdf.image("sean_explains.png", x=10, y=20, w=20)
pdf.image("TicTac.png",  x=195, y=285, w=5)
pdf.set_text_color(0, 0, 0)  # Black text
pdf.ln(15)  # ← Adds 15 units of vertical space




########## RESIDUAL REFERENCE
# Step 1: Create and save the graph with matplotlib
earliest = datetime(2099, 6, 23, 15, 30)
latest = datetime(1970,1,1,00,00,00)
fig, ax = plt.subplots()
for j in range(len(residual_ref)):
    residual_current = residual_ref[j]
    x = residual_current["Epoch"]
    y = residual_current["Residuals"]
    x_cov= []
    for i in range(len(x)):
        x_cov.append(datetime.fromisoformat(x[i]))
    earliest = min(earliest, min(x_cov))
    latest = max(latest, max(x_cov))
    ax.plot(x_cov, y, marker='o', label= str(j+1) )


step = timedelta(hours=3)
x_grid = []
current = earliest
while current <= latest:
    x_grid.append(current)
    current += step

ax.set_xticks(x_grid)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))

plt.gcf().autofmt_xdate()  # Auto-rotate date labels
plt.xlabel("epoch")
plt.ylabel("rad")
plt.grid(True)
plt.title("Reference Orbit Residuals")
plt.legend()
plt.legend(loc='upper left')      # Choose position
plt.legend(fontsize=10)           # Set font size

graph_filename = "graph_ref.png"
plt.savefig(graph_filename)
plt.close()

# Step 2: Insert the image into a PDF with FPDF
pdf.set_font("Arial", size=12)

# Insert the graph image (you can adjust x, y, w, h for position and size)
pdf.image(graph_filename, x=10, y=40, w=100)

pdf.set_font("Times", style="B", size=6)
pdf.set_xy(10,115)


total_table_height = 100  # mm
num_rows = len(residual_ref)
row_height = total_table_height / num_rows

residual_ref_label = ["RMSE","Mean",
              "std"]
pdf.set_x(pdf.l_margin)
pdf.cell(col_width/2, row_height, "Orbit", border=1, align="C")
for label in residual_ref_label:
    pdf.cell(col_width, row_height, label, border=1, align="C")    
pdf.ln(row_height)
number = len(residual_ref)
for x in range(number):
    pdf.cell(col_width/2, row_height, str(x + 1), border=1, align="C")
    residual_ref_current = residual_ref[x]
    pdf.cell(col_width, row_height, str(residual_ref_current["RMSE"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(residual_ref_current["Mean"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(residual_ref_current["std"]), border=1, align="C")
    pdf.ln(row_height)


##################### RESIDUAL CANIDATE
# Step 1: Create and save the graph with matplotlib
earliest = datetime(2099, 6, 23, 15, 30)
latest = datetime(1970,1,1,00,00,00)
fig, ax_cand = plt.subplots()
for j in range(len(residual_cand)):
    residual_current = residual_cand[j]
    x = residual_current["Epoch"]
    y = residual_current["Residuals"]
    x_cov= []
    for i in range(len(x)):
        x_cov.append(datetime.fromisoformat(x[i]))
    earliest = min(earliest, min(x_cov))
    latest = max(latest, max(x_cov))
    ax_cand.plot(x_cov, y, marker='o', label= str(j+1) )


step = timedelta(hours=3)
x_grid = []
current = earliest
while current <= latest:
    x_grid.append(current)
    current += step



ax_cand.set_xticks(x_grid)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))

plt.gcf().autofmt_xdate()  # Auto-rotate date labels
plt.xlabel("epoch")
plt.ylabel("rad")
plt.grid(True)
plt.title("Canidate Orbit Residuals")
plt.legend()
plt.legend(loc='upper left')      # Choose position
plt.legend(fontsize=10)           # Set font size

graph_filename = "graph_cand.png"
plt.savefig(graph_filename)
plt.close()

# Step 2: Insert the image into a PDF with FPDF
pdf.set_font("Arial", size=12)

# Insert the graph image (you can adjust x, y, w, h for position and size)
pdf.image(graph_filename, x=100, y=40, w=100)


pdf.set_font("Times", style="B", size=6)
pdf.set_xy(110,115)


total_table_height = 100  # mm
num_rows = len(residual_cand)
row_height = total_table_height / num_rows

residual_cand_label = ["RMSE","Mean",
              "std"]

pdf.set_xy(110,115)
pdf.cell(col_width/2, row_height, "Orbit", border=1, align="C")
for label in residual_cand_label:
    pdf.cell(col_width, row_height, label, border=1, align="C")    
pdf.ln(row_height)
number = len(residual_cand)
for x in range(number):
    pdf.set_x(110)
    pdf.cell(col_width/2, row_height, str(x + 1), border=1, align="C")
    residual_cand_current = residual_cand[x]
    pdf.cell(col_width, row_height, str(residual_cand_current["RMSE"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(residual_cand_current["Mean"]), border=1, align="C")
    pdf.cell(col_width, row_height, str(residual_cand_current["std"]), border=1, align="C")
    pdf.ln(row_height)


pdf.output('report.pdf', 'F')
