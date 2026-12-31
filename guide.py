from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as C
from reportlab.lib.utils import simpleSplit
for n,f in [('R','segoeui'),('B','segoeuib'),('S','seguisym')]:
 fm.registerFont(TTFont(n,'C:/Windows/Fonts/'+f+'.ttf'))
c=Canvas('dist/Windows/CardLab-Tester-Guide.pdf',pagesize=(595,842))
c.setTitle('CardLab | Windows tester guide')
navy='#112239'; teal='#007566'; mint='#73E7C7'; ink='#253D53'; gray='#4F6678'; white='#FFFFFF'; pale='#E6F6F0'
def box(x,y,w,h,col,r=10):
 c.setFillColor(C(col));c.roundRect(x,842-y-h,w,h,r,fill=1,stroke=0)
def t(x,y,s,size=12,font='R',col=ink):
 c.setFillColor(C(col));c.setFont(font,size);c.drawString(x,842-y,s)
def lines(x,y,s,w=460,size=12.3,leading=18):
 a=simpleSplit(s,'R',size,w)
 for i,v in enumerate(a): t(x,y+i*leading,v,size)
 return y+(len(a)-1)*leading
def page(i,title,subtitle):
 box(0,0,595,153,navy,0)
 t(43,38,'♠',19,'S',mint);t(65,38,'CardLab',16,'B',white)
 t(391,37,'WINDOWS   /   TESTER GUIDE',10,'B',mint)
 t(42,90,title,29,'B',white);t(43,122,subtitle,13,'R',white)
 for j,name in enumerate(['Set up','Capture','Send report'],1):
  x=43+172*(j-1)
  box(x,173,164,30,teal if j==i else '#EFF3F6',6)
  t(x+15,193,str(j)+'    '+name,11,'B',white if j==i else gray)
 box(43,796,509,1,'#DCE5EB',0)
 t(43,819,'CardLab    /    Playing card recognition study',10,'R',gray)
 t(499,819,'0'+str(i)+' / 03',10,'B',teal)
def step(y,n,h,s):
 box(43,y-20,29,29,pale,14)
 t(54,y,str(n),12,'B',teal);t(86,y,h,15,'B',navy)
 print(h,lines(86,y+25,s))
def note(y,h,title,s):
 box(43,y,509,h,pale)
 t(60,y+26,title,13,'B',teal)
 print(title,lines(60,y+48,s,470,11.7,17))
page(1,'Open the tester','Windows x64   /   A standard deck and webcam, or matching photos')
step(246,1,'Extract the ZIP','Right-click CardLab-Tester.zip and choose Extract All. Open the extracted folder. Keep the original ZIP separate from your results.')
step(352,2,'Open CardLab.exe','Double-click the app once. Allow time for the first launch. Python and a separate installer are unnecessary. Only open a copy from a trusted sender.')
c.drawImage('dist/Windows/CardLab-First-Launch.jpg',43,842-744,width=265,height=310,preserveAspectRatio=True)
t(330,477,'Your first prompt',15,'B',navy)
lines(330,505,'Read the card name and the view under the preview. The first shot asks for the 5 of Clubs.',215)
lines(330,602,'Prepare a clear surface. Keep faces, addresses, screens and private items out of the photo.',215)
lines(330,700,'Each confirmed photo stays on this PC.',215)
c.showPage()
page(2,'Follow the card prompts','40 arrangements   /   5 views each   /   200 photos in total')
step(247,1,'Choose a camera or a picture','Click Start Test and allow camera access. Hold the requested cards still for the five-second countdown. Alternatively, use Add Photo to choose one matching JPG, PNG or WebP image.')
step(373,2,'Check the frozen image','Select Confirm & Next only when the cards and view match the prompt. Use Retake if a corner is cut off, a card is wrong or the image is blurry. The camera countdown restarts after you confirm.')
step(505,3,'Change the view','For each group, keep the same cards. Rotate them, tilt the camera, change the distance or shift sideways as directed. For an empty scene, remove all cards. Leave jokers out throughout.')
note(630,128,'Pause and return later','Click Pause during the countdown to stop the camera. If reviewing a picture, confirm it or choose Retake first. You can close the app and reopen it on the same Windows account to continue from the last confirmed shot.')
c.showPage()
page(3,'Return the results','Your photos stay on this PC until you share the results file.')
step(245,1,'Click Save & Export ZIP','Finish the test or pause after at least one confirmed shot for a partial report. Read the contents prompt. If the model is missing, the first export needs internet to download about 5.5 MB from GitHub.')
step(376,2,'Choose a folder and wait','Keep the suggested file name. Both AI checks run locally. Leave the window open until you see the saved file location. If the connection fails, reconnect and retry. Your confirmed shots are saved.')
box(43,475,509,63,navy)
t(61,500,'FILE TO RETURN',10,'B',mint)
t(61,523,'CardLab-Results-<tester ID>.zip',15,'B',white)
step(588,3,'Send the results ZIP to the organizer','Use the agreed private channel. For large files, share a restricted link. Send only the latest results ZIP. CardLab never sends it for you.')
note(666,103,'What you are sharing','The ZIP includes full photos, requested labels, predictions, timings, a random tester ID, processor, memory and Windows details. Check the contents before sharing.')
c.showPage()
c.save()


