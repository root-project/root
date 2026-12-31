// Author: Sergey Linev, GSI  29/06/2026

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "QPaintWidget.h"

#include <iostream>

#include "TCanvas.h"
#include "TROOT.h"
#include "TQt6Canvas.h"
#include "KeySymbols.h"

#include <QtCore/QTimer>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QKeyEvent>
#include <QHelpEvent>
#include <QCloseEvent>
#include <QHash>

#include <QToolTip>
#include <QFont>
#include <QRect>
#include <QPainter>

/** \class QPaintWidget
    \ingroup qt6canvas

Represent area where actual canvas painting is performed

Qt defines `paintEvent` virtual method where all painting should be done.
At this moment QPainter object is created which then used in \ref TVirtualPadPainter API.
*/


////////////////////////////////////////////////////////////////////////////////
/// Constructor

QPaintWidget::QPaintWidget(QWidget *parent) : QWidget(parent)
{
   setObjectName("QPaintWidget");

   setSizeIncrement(QSize(100, 100));

   setUpdatesEnabled(true);
   setMouseTracking(true);

   //setFocusPolicy(Qt::TabFocus);
   setFocusPolicy(Qt::StrongFocus);
   setCursor(Qt::CrossCursor);

   setAcceptDrops(true);

   fCanvas = nullptr;

   fQtScalingfactor = (double) metric(QPaintDevice::PdmDevicePixelRatioScaled)/65536.;
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor

QPaintWidget::~QPaintWidget()
{
}

////////////////////////////////////////////////////////////////////////////////
/// Convert mouse event position to canvas coordinates

QPoint QPaintWidget::scaledMousePoint(QMouseEvent *e)
{
   int scaledX = scaledPosition(e->position().x());
   int scaledY = scaledPosition(e->position().y());
   return QPoint(scaledX, scaledY);
}

////////////////////////////////////////////////////////////////////////////////
/// Generic event handler
///
/// Used to handle tooltip event - if configured

bool QPaintWidget::event(QEvent *event)
{
   if (fShowToolTip && (event->type() == QEvent::ToolTip)) {
      auto *helpEvent = static_cast<QHelpEvent *>(event);

      TObject *selected = fCanvas->GetSelected();
      Int_t px = fCanvas->GetEventX();
      Int_t py = fCanvas->GetEventY();
      QString customText;
      if (selected) {
         customText = QString("%1::%2<br>%3<br>%4, %5<br>%6")
                       .arg(selected->ClassName()).arg(selected->GetName())
                       .arg(selected->GetTitle())
                       .arg(px).arg(py)
                       .arg(selected->GetObjectInfo(px, py));
      } else {
         customText = QString("No selected object<br>%1, %2")
                       .arg(px).arg(py);
      }

      // 4. Force screen coordinates to bypass standard widget offset logic
      QToolTip::showText(helpEvent->globalPos(), customText, this);

      return true; // Event handled successfully
   }

   return QWidget::event(event);
}

////////////////////////////////////////////////////////////////////////////////
/// Resize event handler

void QPaintWidget::resizeEvent(QResizeEvent *)
{
   if (fCanvas) {
      fCanvas->Resize();
      fCanvas->Modified();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Paint event handler
///
/// Only inside this method painting on QWidget is allowed
/// For this temporary QPainter object is created and assigned to fPainter
/// Any attempt to paint outside this method will be blocked - while fPainter will be 0

void QPaintWidget::paintEvent(QPaintEvent *)
{
   try {
      QPainter painter(this);

      fPainter = &painter;

      if (fCanvas)
         ROOT::Experimental::TQt6Canvas::CallCanvasPerformUpdate<TCanvas>(*fCanvas);

      fPainter = nullptr;

   } catch(...) {
      fPainter = nullptr;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Mouse press event handler

void QPaintWidget::mousePressEvent(QMouseEvent *e)
{
   QPoint scaled = scaledMousePoint(e);

   switch(e->button()) {
     case Qt::LeftButton:
        fCanvas->HandleInput(kButton1Down, scaled.x(), scaled.y());
        // emit PadClicked(pad, scaled.x(), scaled.y());
        break;
     case Qt::RightButton : {
        fCanvas->HandleInput(kButton3Down, scaled.x(), scaled.y());
        break;
     }
     case Qt::MiddleButton :
        fCanvas->HandleInput(kButton2Down, scaled.x(), scaled.y());
        // emit SelectedPadChanged(pad);
        break;
     case Qt::NoButton :
        break;
     default:
        break;
   }
   e->accept();
}


////////////////////////////////////////////////////////////////////////////////
/// Mouse move event handler

void QPaintWidget::mouseMoveEvent(QMouseEvent *e)
{
   e->accept();

   if (fCanvas) {
      QPoint pnt = scaledMousePoint(e);

      if (e->buttons() & Qt::LeftButton)
        fCanvas->HandleInput(kButton1Motion, pnt.x(), pnt.y());
      else
        fCanvas->HandleInput(kMouseMotion, pnt.x(), pnt.y());
   }

   if (fShowEventStatus) {
      TObject *selected = fCanvas->GetSelected();
      Int_t px = fCanvas->GetEventX();
      Int_t py = fCanvas->GetEventY();
      QString buffer = "";
      if (selected) {
         buffer = selected->GetName();
         buffer += "  ";
         buffer += selected->GetObjectInfo(px, py);
      } else {
         buffer = "No selected object x = ";
         buffer += QString::number(px);
         buffer += "  y = ";
         buffer += QString::number(py);
      }

      emit CanvasStatusEvent(buffer);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Mouse release event handler

void QPaintWidget::mouseReleaseEvent(QMouseEvent *event)
{
   QPoint scaled = scaledMousePoint(event);

   switch(event->button()) {
      case Qt::LeftButton :
         fCanvas->HandleInput(kButton1Up, scaled.x(), scaled.y());
         break;
      case Qt::RightButton :
         fCanvas->HandleInput(kButton3Up, scaled.x(), scaled.y());
         break;
      case Qt::MiddleButton :
         fCanvas->HandleInput(kButton2Up, scaled.x(), scaled.y());
         break;
      case Qt::NoButton :
         break;
      default:
         break;
   }

   event->accept();
}

////////////////////////////////////////////////////////////////////////////////
/// Mouse double click event handler

void QPaintWidget::mouseDoubleClickEvent(QMouseEvent *event)
{
   QPoint scaled = scaledMousePoint(event);

   switch(event->button()) {
      case Qt::LeftButton : {
         if (!fMaskDoubleClick)
            fCanvas->HandleInput(kButton1Double, scaled.x(), scaled.y());
         break;
      }
      case Qt::RightButton :
         fCanvas->HandleInput(kButton3Double, scaled.x(), scaled.y());
         break;
      case Qt::MiddleButton :
         fCanvas->HandleInput(kButton2Double, scaled.x(), scaled.y());
         break;
      case Qt::NoButton :
         break;
      default:
         break;
   }

   event->accept();
}

////////////////////////////////////////////////////////////////////////////////
/// Wheel event handler

void QPaintWidget::wheelEvent(QWheelEvent *event)
{
   QPoint delta = event->pixelDelta();
   if (delta.isNull())
      delta = event->angleDelta() / 8;
   bool positive = delta.x() > 0 || delta.y() > 0;

   int sx = scaledPosition(event->position().x());
   int sy = scaledPosition(event->position().y());

   fCanvas->HandleInput(positive ? kWheelUp : kWheelDown, sx, sy);

   event->accept();
}

////////////////////////////////////////////////////////////////////////////////
/// Enter event handler

void QPaintWidget::enterEvent(QEnterEvent *event)
{
   QWidget::enterEvent(event);

   fCanvas->HandleInput(kMouseEnter, 0, 0);
}

////////////////////////////////////////////////////////////////////////////////
/// Leave event handler

void QPaintWidget::leaveEvent(QEvent *event)
{
   QWidget::leaveEvent(event);

   fCanvas->HandleInput(kMouseLeave, 0, 0);
}

////////////////////////////////////////////////////////////////////////////////
/// Extract key code from qt event

EKeySym qtKeyToRootKey(const QKeyEvent *event)
{
   // 1. Handle printable 7-bit ASCII characters directly (preserves case & shifted symbols)
   const QString text = event->text();
   if (text.length() == 1) {
      const ushort unicode = text.at(0).unicode();
      if (unicode >= 0x20 && unicode <= 0x7e) {
         return static_cast<EKeySym>(unicode);
      }
   }

   // 2. Map non-printable and special keys
   static const QHash<int, EKeySym> keyMap = {// Misc keys
      {Qt::Key_Escape, kKey_Escape},
      {Qt::Key_Tab, kKey_Tab},
      {Qt::Key_Backtab, kKey_Backtab},
      {Qt::Key_Backspace, kKey_Backspace},
      {Qt::Key_Return, kKey_Return},
      {Qt::Key_Enter, kKey_Enter},
      {Qt::Key_Insert, kKey_Insert},
      {Qt::Key_Delete, kKey_Delete},
      {Qt::Key_Pause, kKey_Pause},
      {Qt::Key_Print, kKey_Print},
      {Qt::Key_SysReq, kKey_SysReq},

      // Cursor movement
      {Qt::Key_Home, kKey_Home},
      {Qt::Key_End, kKey_End},
      {Qt::Key_Left, kKey_Left},
      {Qt::Key_Up, kKey_Up},
      {Qt::Key_Right, kKey_Right},
      {Qt::Key_Down, kKey_Down},
      {Qt::Key_PageUp, kKey_PageUp},
      {Qt::Key_PageDown, kKey_PageDown},

      // Modifiers
      {Qt::Key_Shift, kKey_Shift},
      {Qt::Key_Control, kKey_Control},
      {Qt::Key_Meta, kKey_Meta},
      {Qt::Key_Alt, kKey_Alt},
      {Qt::Key_CapsLock, kKey_CapsLock},
      {Qt::Key_NumLock, kKey_NumLock},
      {Qt::Key_ScrollLock, kKey_ScrollLock},

      // Function keys
      {Qt::Key_F1, kKey_F1},
      {Qt::Key_F2, kKey_F2},
      {Qt::Key_F3, kKey_F3},
      {Qt::Key_F4, kKey_F4},
      {Qt::Key_F5, kKey_F5},
      {Qt::Key_F6, kKey_F6},
      {Qt::Key_F7, kKey_F7},
      {Qt::Key_F8, kKey_F8},
      {Qt::Key_F9, kKey_F9},
      {Qt::Key_F10, kKey_F10},
      {Qt::Key_F11, kKey_F11},
      {Qt::Key_F12, kKey_F12},
      {Qt::Key_F13, kKey_F13},
      {Qt::Key_F14, kKey_F14},
      {Qt::Key_F15, kKey_F15},
      {Qt::Key_F16, kKey_F16},
      {Qt::Key_F17, kKey_F17},
      {Qt::Key_F18, kKey_F18},
      {Qt::Key_F19, kKey_F19},
      {Qt::Key_F20, kKey_F20},
      {Qt::Key_F21, kKey_F21},
      {Qt::Key_F22, kKey_F22},
      {Qt::Key_F23, kKey_F23},
      {Qt::Key_F24, kKey_F24},
      {Qt::Key_F25, kKey_F25},
      {Qt::Key_F26, kKey_F26},
      {Qt::Key_F27, kKey_F27},
      {Qt::Key_F28, kKey_F28},
      {Qt::Key_F29, kKey_F29},
      {Qt::Key_F30, kKey_F30},
      {Qt::Key_F31, kKey_F31},
      {Qt::Key_F32, kKey_F32},
      {Qt::Key_F33, kKey_F33},
      {Qt::Key_F34, kKey_F34},
      {Qt::Key_F35, kKey_F35}
   };

   if (keyMap.contains(event->key())) {
      return keyMap.value(event->key());
   }

   // 3. Fallback for Ctrl+Letter combinations (where event->text() becomes an ASCII control code 0x01..0x1A)
   const int key = event->key();
   if (key >= Qt::Key_A && key <= Qt::Key_Z) {
      const bool shift = event->modifiers() & Qt::ShiftModifier;
      return static_cast<EKeySym>(shift ? key : (key + 0x20));
   }
   if (key >= 0x20 && key <= 0x7e) {
      return static_cast<EKeySym>(key);
   }

   return kKey_Unknown;
}

////////////////////////////////////////////////////////////////////////////////
/// Key event handler

void QPaintWidget::keyPressEvent(QKeyEvent *event)
{
   auto keycode = qtKeyToRootKey(event);

   fCanvas->HandleInput(kKeyPress, 0, keycode);
}
