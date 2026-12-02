\NeedsTeXFormat{LaTeX2e}[2021-11-15]
\ProvidesClass{JKICS}[2026/10/08 JKICS pdfLaTeX and float revision]

% Standard two-column output is required for column and page-wide floats.
\newif\ifjkics@review
\newif\ifjkics@twocolumn
\jkics@twocolumntrue
\DeclareOption{onecolumn}{\jkics@twocolumnfalse}
\DeclareOption{twocolumn}{\jkics@twocolumntrue}
\DeclareOption{review}{\jkics@reviewtrue}
\DeclareOption{final}{\jkics@reviewfalse}
\DeclareOption{titlepage}{\ClassError{JKICS}{Use the review option instead of titlepage}{The frontmatter environment manages the title page.}}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\ifjkics@twocolumn\PassOptionsToClass{twocolumn}{article}\else
  \PassOptionsToClass{onecolumn}{article}\fi
\LoadClass[a4paper,twoside]{article}
\RequirePackage{iftex}
% pdfLaTeX uses TeX font packages; Unicode engines retain the supplied OTFs.
\ifPDFTeX
  \RequirePackage[T1]{fontenc}
  \RequirePackage{textcomp}
\else
  \RequirePackage{fontspec}
\fi
\RequirePackage{xcolor}
\RequirePackage{geometry}
\RequirePackage{indentfirst}
\RequirePackage{fancyhdr}
\RequirePackage{amssymb}
\RequirePackage{kotex}
\RequirePackage[backend=biber,style=ieee]{biblatex}

% Body citations: superscript square brackets; bibliography stays IEEE.
\newrobustcmd*{\jkics@superbrackets}[1]{\mkbibsuperscript{\mkbibbrackets{#1}}}
\DeclareCiteCommand{\cite}[\jkics@superbrackets]
  {\usebibmacro{prenote}}
  {\usebibmacro{citeindex}\usebibmacro{cite}}
  {\multicitedelim}
  {\usebibmacro{postnote}}
\DeclareCiteCommand{\supercite}[\jkics@superbrackets]
  {\usebibmacro{prenote}}
  {\usebibmacro{citeindex}\usebibmacro{cite}}
  {\multicitedelim}
  {\usebibmacro{postnote}}

% Retain the original mathematics for compatibility with existing manuscripts.
\RequirePackage{mathptmx}
\RequirePackage{titlesec}
\RequirePackage{caption}
\RequirePackage{graphicx}
\RequirePackage{flafter} % Do not place floats before their source position.
\RequirePackage[bottom]{footmisc} % Keep title/body notes below bottom floats.
\RequirePackage{placeins}
\RequirePackage{etoolbox}

\newcommand{\headlinecolor}{\normalcolor}
\definecolor{slcolor}{HTML}{882B21}
\ifPDFTeX
  % Type 1 text fonts: no system fonts or koreanfont directory are needed.
  % ko.TeX selects its packaged Nanum Korean fonts in the pdfTeX branch.
  \RequirePackage{tgtermes}
  \RequirePackage{tgheros}
  \RequirePackage{tgcursor}
  % Preserve legacy style command names, not the unavailable OTF typefaces.
  \newcommand\SandollGothicLFont{\sffamily\mdseries\upshape}
  \newcommand\SandollGothicMFont{\sffamily\mdseries\upshape}
  \newcommand\SandollMyeongjoL{\rmfamily\mdseries\upshape}
  \newcommand\NotoSerifKRSBFont{\rmfamily\bfseries\upshape}
  \newcommand\NotoSerifKRMFont{\rmfamily\mdseries\upshape}
  \newcommand\NotoSerifKRRFont{\rmfamily\mdseries\upshape}
  \newcommand\UniversalisRFont{\sffamily\mdseries\upshape}
\else
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{%
  \ClassWarningNoLine{JKICS}{Times New Roman unavailable; using TeX Gyre Termes. Check publication typography}%
  \setmainfont{TeX Gyre Termes}}
\IfFontExistsTF{Arial}{\setsansfont{Arial}}{\setsansfont{TeX Gyre Heros}}
\IfFontExistsTF{Courier New}{\setmonofont{Courier New}}{\setmonofont{TeX Gyre Cursor}}
% Compile from the manuscript directory. Override this path before documentclass
% when keeping the supplied fonts in another directory; include the trailing /.
\providecommand{\JKICSfontpath}{./koreanfont/}
\newcommand{\jkics@font}[2]{%
  \IfFileExists{\JKICSfontpath#2}{%
    \newfontfamily#1[Path=\JKICSfontpath]{#2}%
  }{\ClassError{JKICS}{Required font #2 not found}{Supply the koreanfont directory or define JKICSfontpath before documentclass.}}}
\jkics@font\SandollGothicLFont{SandollGothicNeo1L.otf}
\jkics@font\SandollGothicMFont{SandollGothicNeo1M.otf}
\jkics@font\SandollMyeongjoL{SandollMyeongjoL.otf}
\jkics@font\NotoSerifKRSBFont{NotoSerifKRSemiBold.otf}
\jkics@font\NotoSerifKRMFont{NotoSerifKRMedium.otf}
\jkics@font\NotoSerifKRRFont{NotoSerifKRRegular.otf}
\jkics@font\UniversalisRFont{UniversalisR.otf}
\fi

\geometry{a4paper,top=0.55in,bottom=0.55in,left=0.77in,right=0.77in,
  includeheadfoot,headheight=38pt,headsep=12pt,footskip=20pt}
\setlength\columnsep{0.39in}
\setlength\parindent{0.14in}
\renewcommand\normalsize{%
  \@setfontsize\normalsize{10.5pt}{15pt}%
  \abovedisplayskip 10pt plus 2pt minus 5pt
  \abovedisplayshortskip 0pt plus 3pt
  \belowdisplayshortskip 6pt plus 3pt minus 3pt
  \belowdisplayskip\abovedisplayskip
  \let\@listi\@listI}
\normalsize

% Permit useful float occupancy without forcing every figure into the text.
\def\fps@figure{tbp}
\def\fps@table{tbp}
\setcounter{topnumber}{3}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{4}
\setcounter{dbltopnumber}{2}
\renewcommand\topfraction{0.85}
\renewcommand\bottomfraction{0.65}
\renewcommand\textfraction{0.10}
\renewcommand\floatpagefraction{0.60}
\renewcommand\dbltopfraction{0.85}
\renewcommand\dblfloatpagefraction{0.60}
\setlength\floatsep{10pt plus 2pt minus 2pt}
\setlength\textfloatsep{12pt plus 2pt minus 2pt}
\setlength\intextsep{10pt plus 2pt minus 2pt}
\setlength\dblfloatsep{10pt plus 2pt minus 2pt}
\setlength\dbltextfloatsep{12pt plus 2pt minus 2pt}
\raggedbottom

% Metadata remains compatible with existing manuscripts using def.
\providecommand\funding{}
\providecommand\pubyear{}
\providecommand\pubmonth{}
\providecommand\pubvol{}
\providecommand\pubiss{}
\providecommand\artidx{}
\providecommand\paperdoi{}
\newcommand\shorttitle[1]{\gdef\jkics@shorttitle{#1}}
\def\jkics@shorttitle{\@title}
\author{}

\newcommand\authorrefmark[1]{\footnotemark[#1]}
\newcommand\firstauthormark{\ensuremath{\blacklozenge}}
\newcommand\corresauthormark{\ensuremath{\circ}}
\newcommand\authormark[1]{\ensuremath{#1}}
\newcommand\firstauthormarksuper{\textsuperscript{\firstauthormark}}
\newcommand\corresauthormarksuper{\textsuperscript{\corresauthormark}}
\newcommand\authormarksuper[1]{\textsuperscript{\ensuremath{#1}}}
% Keep symbols local to title notes; body footnotes retain Arabic numbering.
\def\jkics@fnsymbol#1{\ifcase#1\or\firstauthormark\or
  \ensuremath{\dagger}\or\ensuremath{\ddagger}\or
  \textsection\or\textparagraph\or\ensuremath{\|}\or
  **\or\ensuremath{\dagger\dagger}\or\ensuremath{\ddagger\ddagger}\or
  \textreferencemark\else\@ctrerr\fi}
\renewcommand\footnoterule{\kern-3pt\hrule width\columnwidth height0.5pt\kern2.5pt}
\newif\ifjkics@frontmatter
\def\jkics@affiliations{}
\newcommand\jkics@foottext[2]{\begingroup
  \renewcommand\thefootnote{#1}%
  \footnotetext[0]{\fontsize{8.5pt}{11pt}\selectfont #2}%
  \endgroup}
\newcommand\customfootnotetext[2]{%
  \ifjkics@review\else
    \ifjkics@frontmatter
      \gappto\jkics@affiliations{\jkics@foottext{#1}{#2}}%
    \else\jkics@foottext{#1}{#2}\fi
  \fi}
\newcommand\customfootnotetextnomark[1]{\customfootnotetext{}{#1}}
\newcommand\firstauthoraffil[1]{\customfootnotetext{\firstauthormark}{#1}}
\newcommand\corresauthoraffil[1]{\customfootnotetext{\corresauthormark}{#1}}
\newcommand\authoraffil[2]{\customfootnotetext{#1}{#2}}

\newcommand\jkics@title{%
  \begingroup
  \renewcommand\thefootnote{\jkics@fnsymbol\c@footnote}%
  \ifjkics@review\let\thanks\@gobble\fi
  \vspace*{6pt}%
  \begin{center}
    {\normalfont\fontsize{17.5pt}{22pt}\selectfont\@title\par}%
    \ifjkics@review\else
      \ifx\@author\@empty\else
        \medskip
        {\normalfont\fontsize{11.5pt}{16.8pt}\selectfont
          \begin{tabular}[t]{c}\@author\end{tabular}\par}%
      \fi
    \fi
  \end{center}
  \endgroup}
\newcommand\jkics@titlenotes{%
  \begingroup
    \renewcommand\thefootnote{\jkics@fnsymbol\c@footnote}%
    \ifjkics@review\else
      \@thanks
      \ifdefempty{\funding}{}{\jkics@foottext{\textreferencemark}{\funding}}%
      \jkics@affiliations
    \fi
  \endgroup
  \global\let\@thanks\@empty
  \global\let\jkics@affiliations\@empty
  \setcounter{footnote}{0}}
\renewcommand\maketitle{%
  \ifjkics@frontmatter
    \jkics@title
  \else
    \if@twocolumn\twocolumn[{\jkics@title}]\else\jkics@title\fi
    \jkics@titlenotes
    \thispagestyle{jkicsfirst}%
  \fi}
% Put maketitle, abstract, keywords and affiliation declarations in this block.
% Notes are emitted AFTER the full-width top box, so footnote inserts survive.
\NewDocumentEnvironment{frontmatter}{+b}{%
  \jkics@frontmattertrue
  \ifjkics@review
    \onecolumn #1\par
    \jkics@frontmatterfalse\jkics@titlenotes
    \thispagestyle{jkicsfirst}\clearpage\twocolumn
  \else
    \if@twocolumn\twocolumn[{#1\par\vspace{12pt}}]\else #1\par\fi
    \jkics@frontmatterfalse\jkics@titlenotes
    \thispagestyle{jkicsfirst}%
  \fi
}{}
\renewcommand\abstractname{ABSTRACT}
\renewenvironment{abstract}{%
  \par\begingroup
  \begin{center}\fontsize{10.5pt}{16.8pt}\SandollGothicLFont\abstractname\end{center}%
  \fontsize{10pt}{16pt}\selectfont\ignorespaces
}{\par\endgroup}
\newcommand\keywords[1]{\par\begingroup
  \fontsize{9.5pt}{15pt}\selectfont\noindent
  {\SandollGothicMFont Key Words: }{\SandollGothicLFont #1}\par
  \endgroup}

\renewcommand\thesection{\Roman{section}}
\renewcommand\thesubsection{\arabic{section}.\arabic{subsection}}
\renewcommand\thesubsubsection{\thesubsection.\arabic{subsubsection}}
\let\jkics@appendix\appendix
\renewcommand\appendix{\jkics@appendix
  \renewcommand\thesubsection{\thesection.\arabic{subsection}}}
\titleformat{\section}{\centering\fontsize{11.5pt}{15pt}\SandollGothicMFont}
  {{\NotoSerifKRRFont\thesection}.}{1ex}{}
\titleformat*{\subsection}{\fontsize{10.5pt}{15pt}\SandollGothicMFont}
\titleformat*{\subsubsection}{\fontsize{10pt}{15pt}\SandollGothicMFont}
\renewcommand\figurename{Fig.}
\renewcommand\tablename{Table}
\DeclareCaptionFont{jkics}{\fontsize{9.5pt}{12pt}\SandollGothicLFont}
\captionsetup{font=jkics,labelsep=period,skip=6pt}
\captionsetup[table]{position=top}

\newcommand\jkics@journal{The Journal of Korean Institute of Communications and Information Sciences}
% Keep the template header geometry even before publication data is assigned.
% These visible xx strings are placeholders, never actual publication metadata.
\newcommand\jkics@value[1]{\ifdefempty{#1}{xx}{#1}}
\newcommand\jkics@issue{%
  \space '\jkics@value{\pubyear}-\jkics@value{\pubmonth}%
  \space Vol~\jkics@value{\pubvol}\space No.~\jkics@value{\pubiss}}
\newcommand\jkics@articleid{%
  \jkics@value{\pubyear}-\jkics@value{\pubvol}-%
  \jkics@value{\pubiss}-\jkics@value{\artidx}}
\newcommand\jkics@headfont{\normalfont\fontsize{9pt}{10.8pt}\selectfont}
\newcommand\jkics@footer{\fontsize{10.5pt}{12pt}\UniversalisRFont\thepage}
\pagestyle{fancy}
\fancyhf{}
\renewcommand\headrulewidth{0.4pt}
\fancyhead[LE]{\jkics@headfont\parbox{\textwidth}{\jkics@journal\jkics@issue}}
\fancyhead[RO]{\jkics@headfont\let\thanks\@gobble
  \parbox{\textwidth}{\raggedleft 논문 / \jkics@shorttitle}}
\fancyfoot[LE,RO]{\jkics@footer}
\fancypagestyle{jkicsfirst}{%
  \fancyhf{}
  % Shared first baseline; DOI stays right aligned on the second line.
  \fancyhead[L]{\jkics@headfont\parbox{\textwidth}{%
    \makebox[\textwidth][l]{%
      {\fontsize{9.5pt}{10.8pt}\SandollMyeongjoL\selectfont
       논문\space\textrm{\jkics@articleid}}\hfill
      \jkics@journal\jkics@issue}%
    \\\null\hfill https://doi.org/\ifdefempty{\paperdoi}{xx.xxxx/kics.xxxx.xx.x.x}{\paperdoi}}}%
  \fancyfoot[LE,RO]{\jkics@footer}}
\endinput
