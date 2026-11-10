// initialization of EVE

function initEVE() {
   if (globalThis.EVE)
      return Promise.resolve(globalThis.EVE);

   return Promise.all([import('jsrootsys/modules/core.mjs'),
                       import('jsrootsys/modules/draw.mjs'),
                       import('jsrootsys/modules/gui/menu.mjs'),
                       import('jsrootsys/modules/base/colors.mjs')])
    .then(arr => {
       globalThis.EVE = {};
       globalThis.EVE.JSR = Object.assign({}, ...arr); // JSROOT functionality
       return globalThis.EVE;
     });
}

export { initEVE };
