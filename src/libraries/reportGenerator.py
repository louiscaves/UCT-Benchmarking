from fpdf import FPDF

title = 'UCTP Benchmark Results'


pdf = FPDF()
pdf.add_page()
pdf.set_title(title)
pdf.set_author('Binyamin Stivi,')
pdf.set_font('Times','B',16)
pdf.cell(40,40,'UCTP Benchmark Results')
pdf.output('report.pdf', 'F')
