/// \file
/// \ingroup tutorial_gl
/// Display a 3D histogram using GL (box option).
///
/// \macro_image(nobatch)
/// \macro_code
///
/// \author  Timur Pocheptsov, Sergey Linev

void glbox(bool gl = true)
{
   gStyle->SetCanvasPreferGL(gl);
   TCanvas *c = new TCanvas("glbox", "TH3 Drawing", 100, 10, 850, 400);

   Bool_t support_glbox = c->UseGL() || c->IsWeb();

   if (!support_glbox)
      ::Warning("glbox",
                "To use glbox draw option, you need either OpenGL or Web rendering enabled");

   auto title = new TPaveLabel(0.04, 0.86, 0.96, 0.98, "\"glbox\" and \"glbox1\" options for TH3.");
   title->SetFillColor(32);
   c->Add(title);

   auto boxPad = new TPad("box", "box", 0.02, 0.02, 0.48, 0.82);
   c->Add(boxPad);

   TH3F *h31 = new TH3F("h31", "h31", 10, -1, 1, 10, -1, 1, 10, -1, 1);
   TF3 *gxy = new TF3("gaus2", "xygaus");
   gxy->SetParameters(1, 0, 1, 0, 0.3);
   h31->FillRandom("gaus2");
   h31->SetFillColor(2);
   boxPad->Add(h31, support_glbox ? "glbox" : "box");

   auto box1Pad = new TPad("box1", "box1", 0.52, 0.02, 0.98, 0.82);
   c->Add(box1Pad);

   TH3F *h32 = new TH3F("h32", "h32", 10, -2, 2, 10, -1, 1, 10, -3, 3);
   TF3 *g3 = new TF3("gaus3", "xyzgaus");
   g3->SetParameters(1, 0, 1, 0, 1, 0, 1);
   h32->FillRandom("gaus3");
   h32->SetFillColor(4);
   box1Pad->Add(h32, support_glbox ? "glbox1" : "box1");
}
